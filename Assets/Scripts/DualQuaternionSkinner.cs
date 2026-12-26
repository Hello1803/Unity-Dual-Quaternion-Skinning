// DualQuaternionSkinner.cs  (v2)
// Volume-preserving Dual Quaternion Skinning for Unity, modelled on Blender's implementation:
//   - proper polar decomposition of each bone matrix (rotation vs. scale/shear)
//   - full 3x3 scale/shear matrix blended linearly and applied before the DQ transform
//   - correct normal handling under scale, blend shape normals, mirrored (negative scale) bones
//
// Requirements: Unity 2020.3+, Burst + Mathematics packages.
// The mesh must have "Read/Write" enabled in its import settings.
// Usage: add to a GameObject that has a SkinnedMeshRenderer.

using System.Collections.Generic;
using System.Runtime.CompilerServices;
using Unity.Burst;
using Unity.Collections;
using Unity.Collections.LowLevel.Unsafe;
using Unity.Jobs;
using Unity.Mathematics;
using UnityEngine;

[DefaultExecutionOrder(1000)]
[DisallowMultipleComponent]
[RequireComponent(typeof(SkinnedMeshRenderer))]
public class DualQuaternionSkinner : MonoBehaviour
{
    [Tooltip("0 = normal linear blend skinning, 1 = full dual quaternion skinning.\n" +
             "Set to 0 to verify the result matches Unity's own skinning (pipeline sanity check).")]
    [Range(0f, 1f)] public float dqsAmount = 1f;

    [Tooltip("Recalculate mesh bounds each frame (needed for correct culling).")]
    public bool updateBounds = true;

    [Tooltip("Apply blend shapes (morphs) before skinning.")]
    public bool applyBlendShapes = true;

    [Tooltip("Also apply the normal deltas stored in blend shapes. Turn OFF if shading looks broken\n" +
             "(some exporters write bad normal deltas); the final normals are still skinned correctly.")]
    public bool blendShapeNormals = true;

    // ---------------------------------------------------------------- data
    struct BoneDQ
    {
        public float4 real;       // rotation quaternion
        public float4 dual;       // dual part (encodes translation)
        public float3x3 scaleMat; // scale / shear part: M3 = R * scaleMat
        public float4x4 matrix;   // full matrix, for the linear-blend mix
    }

    struct ShapeDelta
    {
        public NativeArray<float3> pos, nrm;
    }

    SkinnedMeshRenderer smr;
    Mesh srcMesh, dstMesh;
    GameObject child;
    MeshRenderer childRenderer;

    NativeArray<float3> srcPos, srcNrm, workPos, workNrm, dstPos, dstNrm;
    NativeArray<float4> srcTan, dstTan;
    NativeArray<byte> bonesPerVertex;
    NativeArray<int> firstWeight;
    NativeArray<BoneWeight1> weights;
    NativeArray<BoneDQ> boneData;

    Matrix4x4[] bindposes;
    Transform[] bones;
    bool hasNormals, hasTangents, ready;
    readonly Dictionary<int, ShapeDelta> shapeDeltas = new Dictionary<int, ShapeDelta>();

    // ---------------------------------------------------------------- lifecycle
    void OnEnable()
    {
        if (!ready) Init();
        if (!ready) return;
        smr.enabled = false;
        child.SetActive(true);
    }

    void OnDisable()
    {
        if (smr) smr.enabled = true;
        if (child) child.SetActive(false);
    }

    void OnDestroy()
    {
        if (smr) smr.enabled = true;
        DisposeAll();
        if (dstMesh) Destroy(dstMesh);
        if (child) Destroy(child);
    }

    void Init()
    {
        smr = GetComponent<SkinnedMeshRenderer>();
        srcMesh = smr.sharedMesh;
        if (srcMesh == null) { Debug.LogError("DQS: no mesh on SkinnedMeshRenderer.", this); return; }
        if (!srcMesh.isReadable)
        {
            Debug.LogError($"DQS: mesh '{srcMesh.name}' is not readable. Enable Read/Write in its import settings.", this);
            return;
        }

        bones = smr.bones;
        bindposes = srcMesh.bindposes;
        if (bones.Length == 0 || bones.Length != bindposes.Length)
        {
            Debug.LogError("DQS: bones / bindposes mismatch.", this);
            return;
        }

        int n = srcMesh.vertexCount;
        var bpv = srcMesh.GetBonesPerVertex();
        if (bpv.Length != n) { Debug.LogError("DQS: mesh has no skin weights.", this); return; }

        srcPos = ToFloat3(srcMesh.vertices);
        workPos = new NativeArray<float3>(srcPos, Allocator.Persistent);
        dstPos = new NativeArray<float3>(n, Allocator.Persistent);

        hasNormals = srcMesh.normals.Length == n;
        int nn = hasNormals ? n : 1;
        srcNrm = hasNormals ? ToFloat3(srcMesh.normals) : new NativeArray<float3>(1, Allocator.Persistent);
        workNrm = new NativeArray<float3>(srcNrm, Allocator.Persistent);
        dstNrm = new NativeArray<float3>(nn, Allocator.Persistent);

        var tans = srcMesh.tangents;
        hasTangents = tans.Length == n;
        srcTan = new NativeArray<float4>(hasTangents ? n : 1, Allocator.Persistent);
        if (hasTangents) srcTan.Reinterpret<Vector4>().CopyFrom(tans);
        dstTan = new NativeArray<float4>(hasTangents ? n : 1, Allocator.Persistent);

        bonesPerVertex = new NativeArray<byte>(bpv, Allocator.Persistent);
        weights = new NativeArray<BoneWeight1>(srcMesh.GetAllBoneWeights(), Allocator.Persistent);
        firstWeight = new NativeArray<int>(n, Allocator.Persistent);
        int acc = 0;
        for (int i = 0; i < n; i++) { firstWeight[i] = acc; acc += bonesPerVertex[i]; }

        boneData = new NativeArray<BoneDQ>(bones.Length, Allocator.Persistent);

        dstMesh = Instantiate(srcMesh);
        dstMesh.name = srcMesh.name + "_DQS";
        dstMesh.MarkDynamic();

        child = new GameObject(name + "_DQS");
        child.layer = gameObject.layer;
        child.transform.SetParent(transform, false);
        child.AddComponent<MeshFilter>().sharedMesh = dstMesh;
        childRenderer = child.AddComponent<MeshRenderer>();
        childRenderer.sharedMaterials = smr.sharedMaterials;
        childRenderer.shadowCastingMode = smr.shadowCastingMode;
        childRenderer.receiveShadows = smr.receiveShadows;
        childRenderer.lightProbeUsage = smr.lightProbeUsage;
        childRenderer.reflectionProbeUsage = smr.reflectionProbeUsage;
        childRenderer.renderingLayerMask = smr.renderingLayerMask;

        ready = true;
    }

    /// <summary>Call if you change materials on the SkinnedMeshRenderer at runtime.</summary>
    public void RefreshMaterials()
    {
        if (ready) childRenderer.sharedMaterials = smr.sharedMaterials;
    }

    // ---------------------------------------------------------------- per frame
    void LateUpdate()
    {
        if (!ready) return;

        // 1. bone matrices -> (rotation, translation) dual quaternion + scale/shear matrix
        Matrix4x4 worldToLocal = transform.worldToLocalMatrix;
        bool anyScale = false;

        for (int i = 0; i < bones.Length; i++)
        {
            Matrix4x4 mm = bones[i] != null
                ? worldToLocal * bones[i].localToWorldMatrix * bindposes[i]
                : Matrix4x4.identity;

            float4x4 m4 = mm;
            float3x3 m3 = new float3x3(m4);
            float3 t = m4.c3.xyz;

            float3x3 rot = DecomposeRotation(m3);
            float4 real = math.normalize(new quaternion(rot).value);
            float3x3 S = math.mul(math.transpose(rot), m3);

            if (!IsNearIdentity(S)) anyScale = true;

            boneData[i] = new BoneDQ
            {
                real = real,
                dual = 0.5f * DQMath.QMul(new float4(t, 0f), real),
                scaleMat = S,
                matrix = m4
            };
        }

        // 2. blend shapes (positions + normals)
        JobHandle dep = default;
        bool blended = false;
        if (applyBlendShapes && srcMesh.blendShapeCount > 0)
        {
            for (int s = 0; s < srcMesh.blendShapeCount; s++)
            {
                float w = smr.GetBlendShapeWeight(s);
                if (math.abs(w) < 1e-4f) continue;

                if (!blended)
                {
                    workPos.CopyFrom(srcPos);
                    if (hasNormals) workNrm.CopyFrom(srcNrm);
                    blended = true;
                }

                // Unity semantics: frames store absolute deltas at given weights; interpolate between them
                ResolveFrames(s, srcMesh.GetBlendShapeFrameCount(s), w,
                              out int f0, out float k0, out int f1, out float k1);
                dep = ScheduleShape(s, f0, k0, dep);
                if (k1 != 0f) dep = ScheduleShape(s, f1, k1, dep);
            }
        }

        // 3. skin
        var job = new SkinJob
        {
            srcPos = blended ? workPos : srcPos,
            srcNrm = blended ? workNrm : srcNrm,
            srcTan = srcTan,
            bonesPerVertex = bonesPerVertex,
            firstWeight = firstWeight,
            weights = weights,
            bones = boneData,
            dqsAmount = dqsAmount,
            anyScale = anyScale,
            hasNormals = hasNormals,
            hasTangents = hasTangents,
            dstPos = dstPos,
            dstNrm = dstNrm,
            dstTan = dstTan
        };
        job.Schedule(srcPos.Length, 64, dep).Complete();

        // 4. upload
        dstMesh.SetVertices(dstPos.Reinterpret<Vector3>());
        if (hasNormals) dstMesh.SetNormals(dstNrm.Reinterpret<Vector3>());
        if (hasTangents) dstMesh.SetTangents(dstTan.Reinterpret<Vector4>());
        if (updateBounds) dstMesh.RecalculateBounds();
    }

    // ---------------------------------------------------------------- helpers
    /// <summary>
    /// Polar decomposition M = R * S. Returns the closest proper rotation R (det = +1).
    /// Handles non-uniform scale, shear and mirrored (negative-scale) matrices.
    /// </summary>
    static float3x3 DecomposeRotation(float3x3 m)
    {
        float det = math.determinant(m);
        if (math.abs(det) < 1e-10f) return float3x3.identity;

        float3x3 r = det < 0f ? -m : m; // mirrored: make it a proper rotation, S absorbs the flip
        for (int i = 0; i < 24; i++)
        {
            float3x3 next = 0.5f * (r + math.transpose(math.inverse(r)));
            float3x3 d = next - r;
            r = next;
            if (math.lengthsq(d.c0) + math.lengthsq(d.c1) + math.lengthsq(d.c2) < 1e-12f) break;
        }
        return r;
    }

    static bool IsNearIdentity(float3x3 s)
    {
        float e = math.lengthsq(s.c0 - new float3(1, 0, 0))
                + math.lengthsq(s.c1 - new float3(0, 1, 0))
                + math.lengthsq(s.c2 - new float3(0, 0, 1));
        return e < 1e-7f;
    }

    void ResolveFrames(int s, int frames, float w, out int f0, out float k0, out int f1, out float k1)
    {
        f1 = 0; k1 = 0f;
        float first = srcMesh.GetBlendShapeFrameWeight(s, 0);
        float last = srcMesh.GetBlendShapeFrameWeight(s, frames - 1);

        if (frames == 1 || w <= first) { f0 = 0; k0 = w / math.max(first, 1e-4f); return; }
        if (w >= last) { f0 = frames - 1; k0 = w / math.max(last, 1e-4f); return; }

        for (int i = 0; i < frames - 1; i++)
        {
            float a = srcMesh.GetBlendShapeFrameWeight(s, i);
            float b = srcMesh.GetBlendShapeFrameWeight(s, i + 1);
            if (w >= a && w < b)
            {
                float t = (w - a) / math.max(b - a, 1e-6f);
                f0 = i; k0 = 1f - t; f1 = i + 1; k1 = t;
                return;
            }
        }
        f0 = frames - 1; k0 = 1f;
    }

    JobHandle ScheduleShape(int shape, int frame, float factor, JobHandle dep)
    {
        ShapeDelta sd = GetShapeDelta(shape, frame);
        return new AddDeltaJob
        {
            pos = workPos,
            nrm = workNrm,
            dPos = sd.pos,
            dNrm = sd.nrm,
            hasNormals = hasNormals && blendShapeNormals,
            w = factor
        }.Schedule(srcPos.Length, 256, dep);
    }

    [ContextMenu("Log Blend Shape Info")]
    void LogBlendShapeInfo()
    {
        var r = GetComponent<SkinnedMeshRenderer>();
        var m = r != null ? r.sharedMesh : null;
        if (m == null) { Debug.Log("DQS: no mesh."); return; }

        int multi = 0;
        var sb = new System.Text.StringBuilder();
        sb.AppendLine($"DQS: '{m.name}' has {m.blendShapeCount} blend shapes, {m.vertexCount} vertices.");
        for (int s = 0; s < m.blendShapeCount; s++)
        {
            int fc = m.GetBlendShapeFrameCount(s);
            if (fc > 1) multi++;
            float w = r.GetBlendShapeWeight(s);
            if (Mathf.Abs(w) > 1e-4f || fc > 1)
            {
                sb.Append($"  [{s}] {m.GetBlendShapeName(s)}  weight={w:0.##}  frames={fc} (");
                for (int f = 0; f < fc; f++) sb.Append(m.GetBlendShapeFrameWeight(s, f)).Append(f < fc - 1 ? ", " : "");
                sb.AppendLine(")");
            }
        }
        sb.AppendLine($"Shapes with more than one frame: {multi}");
        Debug.Log(sb.ToString(), this);
    }

    ShapeDelta GetShapeDelta(int shape, int frame)
    {
        int key = shape * 4096 + frame;
        if (shapeDeltas.TryGetValue(key, out var cached)) return cached;

        int n = srcMesh.vertexCount;
        var dv = new Vector3[n];
        var dn = new Vector3[n];
        var dt = new Vector3[n];
        srcMesh.GetBlendShapeFrameVertices(shape, frame, dv, dn, dt);

        var sd = new ShapeDelta
        {
            pos = ToFloat3(dv),
            nrm = hasNormals ? ToFloat3(dn) : new NativeArray<float3>(1, Allocator.Persistent)
        };
        shapeDeltas[key] = sd; // cached lazily, only for morphs/frames actually used
        return sd;
    }

    static NativeArray<float3> ToFloat3(Vector3[] v)
    {
        var a = new NativeArray<float3>(v.Length, Allocator.Persistent);
        a.Reinterpret<Vector3>().CopyFrom(v);
        return a;
    }

    void DisposeAll()
    {
        if (srcPos.IsCreated) srcPos.Dispose();
        if (srcNrm.IsCreated) srcNrm.Dispose();
        if (srcTan.IsCreated) srcTan.Dispose();
        if (workPos.IsCreated) workPos.Dispose();
        if (workNrm.IsCreated) workNrm.Dispose();
        if (dstPos.IsCreated) dstPos.Dispose();
        if (dstNrm.IsCreated) dstNrm.Dispose();
        if (dstTan.IsCreated) dstTan.Dispose();
        if (bonesPerVertex.IsCreated) bonesPerVertex.Dispose();
        if (firstWeight.IsCreated) firstWeight.Dispose();
        if (weights.IsCreated) weights.Dispose();
        if (boneData.IsCreated) boneData.Dispose();
        foreach (var kv in shapeDeltas)
        {
            if (kv.Value.pos.IsCreated) kv.Value.pos.Dispose();
            if (kv.Value.nrm.IsCreated) kv.Value.nrm.Dispose();
        }
        shapeDeltas.Clear();
        ready = false;
    }

    // ---------------------------------------------------------------- math
    static class DQMath
    {
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static float4 QMul(float4 a, float4 b)
        {
            return new float4(
                a.w * b.xyz + b.w * a.xyz + math.cross(a.xyz, b.xyz),
                a.w * b.w - math.dot(a.xyz, b.xyz));
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static float3 Rotate(float4 q, float3 v)
        {
            return v + 2f * math.cross(q.xyz, math.cross(q.xyz, v) + q.w * v);
        }
    }

    // ---------------------------------------------------------------- jobs
    [BurstCompile]
    struct AddDeltaJob : IJobParallelFor
    {
        public NativeArray<float3> pos, nrm;
        [ReadOnly] public NativeArray<float3> dPos, dNrm;
        public bool hasNormals;
        public float w;

        public void Execute(int i)
        {
            pos[i] += dPos[i] * w;
            if (hasNormals) nrm[i] += dNrm[i] * w;
        }
    }

    [BurstCompile]
    struct SkinJob : IJobParallelFor
    {
        [ReadOnly] public NativeArray<float3> srcPos, srcNrm;
        [ReadOnly] public NativeArray<float4> srcTan;
        [ReadOnly] public NativeArray<byte> bonesPerVertex;
        [ReadOnly] public NativeArray<int> firstWeight;
        [ReadOnly] public NativeArray<BoneWeight1> weights;
        [ReadOnly] public NativeArray<BoneDQ> bones;
        public float dqsAmount;
        public bool anyScale, hasNormals, hasTangents;

        [NativeDisableParallelForRestriction] public NativeArray<float3> dstPos, dstNrm;
        [NativeDisableParallelForRestriction] public NativeArray<float4> dstTan;

        public void Execute(int i)
        {
            float3 p = srcPos[i];
            float3 n = hasNormals ? srcNrm[i] : float3.zero;
            float4 tan = hasTangents ? srcTan[i] : float4.zero;

            int count = bonesPerVertex[i];
            int start = firstWeight[i];

            if (count == 0)
            {
                dstPos[i] = p;
                if (hasNormals) dstNrm[i] = math.normalizesafe(n);
                if (hasTangents) dstTan[i] = tan;
                return;
            }

            bool useLinear = dqsAmount < 0.999f;

            // pivot = highest weight bone (Unity sorts weights descending)
            float4 pivot = bones[weights[start].boneIndex].real;

            float4 r = float4.zero, d = float4.zero;
            float3x3 S = float3x3.zero;
            float wsum = 0f;
            float3 lp = float3.zero, ln = float3.zero, lt = float3.zero;

            for (int k = 0; k < count; k++)
            {
                BoneWeight1 bw = weights[start + k];
                BoneDQ b = bones[bw.boneIndex];
                float w = bw.weight;

                // keep all quaternions in the same hemisphere (shortest path)
                float sign = math.dot(b.real, pivot) < 0f ? -1f : 1f;
                r += b.real * (w * sign);
                d += b.dual * (w * sign);
                wsum += w;

                if (anyScale) S += b.scaleMat * w;

                if (useLinear)
                {
                    lp += math.mul(b.matrix, new float4(p, 1f)).xyz * w;
                    float3x3 m3 = new float3x3(b.matrix);
                    if (hasNormals) ln += math.mul(m3, n) * w;
                    if (hasTangents) lt += math.mul(m3, tan.xyz) * w;
                }
            }

            float invW = 1f / math.max(wsum, 1e-6f);

            float len = math.max(math.length(r), 1e-8f);
            r /= len;
            d /= len;
            float3 trans = 2f * DQMath.QMul(d, new float4(-r.xyz, r.w)).xyz;

            // scale / shear first (in bind space), then rigid dual-quaternion transform
            float3 ps = p, ns = n, ts = tan.xyz;
            if (anyScale)
            {
                S *= invW;
                ps = math.mul(S, p);
                if (hasTangents) ts = math.mul(S, tan.xyz);
                if (hasNormals)
                {
                    float det = math.determinant(S);
                    if (math.abs(det) > 1e-8f)
                        ns = math.mul(math.transpose(math.inverse(S)), n); // inverse-transpose for normals
                }
            }

            float3 outP = DQMath.Rotate(r, ps) + trans;
            float3 outN = hasNormals ? DQMath.Rotate(r, ns) : float3.zero;
            float3 outT = hasTangents ? DQMath.Rotate(r, ts) : float3.zero;

            if (useLinear)
            {
                outP = math.lerp(lp * invW, outP, dqsAmount);
                if (hasNormals) outN = math.lerp(math.normalizesafe(ln), math.normalizesafe(outN), dqsAmount);
                if (hasTangents) outT = math.lerp(math.normalizesafe(lt), math.normalizesafe(outT), dqsAmount);
            }

            dstPos[i] = outP;
            if (hasNormals) dstNrm[i] = math.normalizesafe(outN);
            if (hasTangents) dstTan[i] = new float4(math.normalizesafe(outT), tan.w);
        }
    }
}
