"use client";
/**
 * The single WebGL moment on the site: a rotatable 3-D scatter of the fused
 * trunk embeddings, coloured by predicted class. Points come from
 * embeddings_3d.json — real UMAP (or t-SNE) coordinates of test participants,
 * not a decorative particle field.
 *
 * Rendered with instanced geometry so 1500 points cost one draw call, and
 * mounted lazily so the WebGL context is only created when it scrolls into view.
 */
import { Canvas } from "@react-three/fiber";
import { OrbitControls } from "@react-three/drei";
import { useEffect, useMemo, useRef, useState } from "react";
import * as THREE from "three";
import { getEmbeddings3D } from "@/lib/artifacts";
import { prettyClass, severityColor } from "@/lib/format";
import type { Embeddings3D } from "@/lib/types";

function Points({ data }: { data: Embeddings3D }) {
  const meshRef = useRef<THREE.InstancedMesh>(null);

  const colors = useMemo(() => {
    const array = new Float32Array(data.points.length * 3);
    data.points.forEach((point, i) => {
      const color = new THREE.Color(severityColor(data.class_names[point.c] ?? "Healthy"));
      array[i * 3] = color.r; array[i * 3 + 1] = color.g; array[i * 3 + 2] = color.b;
    });
    return array;
  }, [data]);

  useEffect(() => {
    const mesh = meshRef.current;
    if (!mesh) return;
    const matrix = new THREE.Matrix4();
    data.points.forEach((point, i) => {
      // Confidence drives point size, so uncertain participants read as smaller
      // rather than needing a second visual channel.
      const scale = 0.6 + 0.8 * (point.conf ?? 0.5);
      matrix.makeScale(scale, scale, scale);
      matrix.setPosition(point.x * 5, point.y * 5, point.z * 5);
      mesh.setMatrixAt(i, matrix);
    });
    mesh.instanceMatrix.needsUpdate = true;
  }, [data]);

  return (
    <instancedMesh ref={meshRef} args={[undefined, undefined, data.points.length]}>
      <sphereGeometry args={[0.055, 10, 10]}>
        <instancedBufferAttribute attach="attributes-color" args={[colors, 3]} />
      </sphereGeometry>
      <meshBasicMaterial vertexColors toneMapped={false} />
    </instancedMesh>
  );
}

export function EmbeddingScatter() {
  const [data, setData] = useState<Embeddings3D | null>(null);
  const [visible, setVisible] = useState(false);
  const containerRef = useRef<HTMLDivElement>(null);

  useEffect(() => { getEmbeddings3D().then(setData); }, []);

  useEffect(() => {
    const element = containerRef.current;
    if (!element) return;
    const observer = new IntersectionObserver(
      ([entry]) => { if (entry.isIntersecting) { setVisible(true); observer.disconnect(); } },
      { rootMargin: "200px" },
    );
    observer.observe(element);
    return () => observer.disconnect();
  }, []);

  const empty = !data || data.points.length === 0;

  return (
    <div ref={containerRef}>
      <div className="panel relative aspect-[16/10] w-full overflow-hidden">
        {empty ? (
          <div className="flex h-full items-center justify-center px-6 text-center">
            <p className="max-w-sm text-sm text-muted">
              No embedding projection yet. Run{" "}
              <code className="font-mono text-xs">python run_all.py --fast</code> then{" "}
              <code className="font-mono text-xs">scripts/09_export_web_artifacts.py</code>.
            </p>
          </div>
        ) : visible ? (
          <Canvas camera={{ position: [7, 5, 7], fov: 45 }} dpr={[1, 2]}>
            <color attach="background" args={["#FAFAF9"]} />
            <Points data={data} />
            <OrbitControls enablePan={false} autoRotate autoRotateSpeed={0.5}
              minDistance={4} maxDistance={16} />
          </Canvas>
        ) : null}
      </div>

      {!empty && (
        <div className="mt-4 flex flex-wrap items-center gap-x-6 gap-y-2">
          {data.class_names.map((name) => (
            <span key={name} className="inline-flex items-center gap-2 label">
              <span className="h-2 w-2 rounded-full" style={{ background: severityColor(name) }} />
              {prettyClass(name)}
            </span>
          ))}
          <span className="label ml-auto">
            {data.n_points} test participants · {data.method} · drag to rotate
          </span>
        </div>
      )}
    </div>
  );
}
