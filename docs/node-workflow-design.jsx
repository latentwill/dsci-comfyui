import { useState } from "react";

const NODE_COLORS = {
  checkpoint: { bg: "#4a3b6b", border: "#7c6aad", text: "#e8e0ff" },
  embedding: { bg: "#2d5a3d", border: "#4a9e6b", text: "#d4f5e0" },
  multi: { bg: "#2d4a5a", border: "#4a8a9e", text: "#d4ecf5" },
  loader: { bg: "#3d4a2d", border: "#7a9e4a", text: "#e0f5d4" },
  sampler: { bg: "#3b3b5a", border: "#6a6aad", text: "#e0e0ff" },
};

const TYPE_COLORS = {
  model: "#9e6aff",
  conditioning: "#ff9e6a",
  embed: "#6aff9e",
  latent: "#ff6a9e",
};

function Port({ label, side, type }) {
  return (
    <div
      style={{
        display: "flex",
        alignItems: "center",
        gap: 6,
        flexDirection: side === "left" ? "row" : "row-reverse",
        fontSize: 11,
        color: "#ccc",
        padding: "2px 0",
      }}
    >
      <div
        style={{
          width: 10,
          height: 10,
          borderRadius: "50%",
          background: TYPE_COLORS[type] || "#aaa",
          border: "2px solid rgba(255,255,255,0.3)",
          flexShrink: 0,
        }}
      />
      <span>{label}</span>
    </div>
  );
}

function Node({ title, color, params, inputs, outputs, x, y, width = 220, badge, subtle }) {
  const c = NODE_COLORS[color] || NODE_COLORS.checkpoint;
  return (
    <div
      style={{
        position: "absolute",
        left: x,
        top: y,
        width,
        background: c.bg,
        border: `2px solid ${c.border}`,
        borderRadius: 8,
        fontFamily: "'Inter', sans-serif",
        overflow: "hidden",
        boxShadow: "0 4px 16px rgba(0,0,0,0.4)",
        opacity: subtle ? 0.5 : 1,
      }}
    >
      <div
        style={{
          background: c.border,
          padding: "6px 12px",
          fontSize: 13,
          fontWeight: 600,
          color: "#fff",
          letterSpacing: 0.3,
          display: "flex",
          justifyContent: "space-between",
          alignItems: "center",
        }}
      >
        <span>{title}</span>
        {badge && (
          <span
            style={{
              fontSize: 9,
              background: "rgba(0,0,0,0.3)",
              padding: "2px 6px",
              borderRadius: 3,
              fontWeight: 400,
            }}
          >
            {badge}
          </span>
        )}
      </div>
      <div style={{ padding: "8px 12px" }}>
        <div style={{ display: "flex", justifyContent: "space-between", gap: 12 }}>
          <div>
            {inputs?.map((inp, i) => (
              <Port key={i} label={inp.label} side="left" type={inp.type} />
            ))}
          </div>
          <div>
            {outputs?.map((out, i) => (
              <Port key={i} label={out.label} side="right" type={out.type} />
            ))}
          </div>
        </div>
        {params && (
          <div
            style={{
              marginTop: 8,
              borderTop: "1px solid rgba(255,255,255,0.1)",
              paddingTop: 8,
            }}
          >
            {params.map((p, i) => (
              <div
                key={i}
                style={{
                  display: "flex",
                  justifyContent: "space-between",
                  alignItems: "center",
                  fontSize: 11,
                  color: c.text,
                  padding: "3px 0",
                }}
              >
                <span style={{ opacity: 0.7 }}>{p.name}</span>
                <span
                  style={{
                    background: p.highlight
                      ? "rgba(74, 158, 107, 0.3)"
                      : "rgba(0,0,0,0.3)",
                    border: p.highlight
                      ? "1px solid rgba(74, 158, 107, 0.5)"
                      : "1px solid transparent",
                    padding: "2px 8px",
                    borderRadius: 4,
                    fontSize: 11,
                    fontFamily: "monospace",
                  }}
                >
                  {p.value}
                </span>
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}

function Wire({ x1, y1, x2, y2, color = "#666" }) {
  const midX = (x1 + x2) / 2;
  return (
    <svg
      style={{
        position: "absolute",
        top: 0,
        left: 0,
        width: "100%",
        height: "100%",
        pointerEvents: "none",
      }}
    >
      <path
        d={`M ${x1} ${y1} C ${midX} ${y1}, ${midX} ${y2}, ${x2} ${y2}`}
        stroke={color}
        strokeWidth={2.5}
        fill="none"
        opacity={0.5}
      />
    </svg>
  );
}

function SingleView() {
  return (
    <div
      style={{
        position: "relative",
        width: "100%",
        height: 340,
        background: "#1a1a2e",
        borderRadius: 12,
        overflow: "hidden",
      }}
    >
      <div
        style={{
          position: "absolute",
          top: 12,
          left: 16,
          fontSize: 13,
          fontWeight: 700,
          color: "#fff",
          opacity: 0.4,
        }}
      >
        SINGLE EMBEDDING
      </div>

      {/* Checkpoint MODEL -> Embedding node */}
      <Wire x1={242} y1={100} x2={330} y2={100} color="#9e6aff" />
      {/* Checkpoint COND -> Embedding node */}
      <Wire x1={242} y1={122} x2={330} y2={122} color="#ff9e6a" />
      {/* Embedding MODEL -> KSampler */}
      <Wire x1={590} y1={100} x2={670} y2={100} color="#9e6aff" />
      {/* Embedding COND -> KSampler */}
      <Wire x1={590} y1={122} x2={670} y2={122} color="#ff9e6a" />

      <Node
        title="Load Checkpoint"
        color="checkpoint"
        x={20}
        y={55}
        width={220}
        params={[{ name: "model", value: "qwen-image.safetensors" }]}
        outputs={[
          { label: "MODEL", type: "model" },
          { label: "COND", type: "conditioning" },
          { label: "VAE", type: "latent" },
        ]}
      />

      <Node
        title="Embedding"
        color="embedding"
        x={330}
        y={55}
        width={260}
        params={[
          { name: "file", value: "my_style.safetensors" },
          { name: "strength", value: "1.0" },
          { name: "dfg_scale", value: "1.5", highlight: true },
          { name: "start_pct", value: "0.0" },
          { name: "end_pct", value: "1.0" },
        ]}
        inputs={[
          { label: "MODEL", type: "model" },
          { label: "COND", type: "conditioning" },
        ]}
        outputs={[
          { label: "MODEL", type: "model" },
          { label: "COND", type: "conditioning" },
        ]}
      />

      <Node
        title="KSampler"
        color="sampler"
        x={670}
        y={55}
        width={200}
        params={[
          { name: "steps", value: "30" },
          { name: "cfg", value: "7.0", highlight: true },
        ]}
        inputs={[
          { label: "MODEL", type: "model" },
          { label: "COND +", type: "conditioning" },
        ]}
        outputs={[{ label: "LATENT", type: "latent" }]}
      />

      <div
        style={{
          position: "absolute",
          bottom: 14,
          left: 16,
          right: 16,
          background: "rgba(74, 158, 107, 0.12)",
          border: "1px solid rgba(74, 158, 107, 0.25)",
          borderRadius: 8,
          padding: "12px 16px",
          fontSize: 12,
          color: "#a0d4b8",
          lineHeight: 1.6,
        }}
      >
        <strong>One node does everything.</strong> Drop it between your checkpoint and
        KSampler — it loads the file, injects the tokens, and handles DFG
        internally. Works like a LoRA node but with an independent style slider.
      </div>
    </div>
  );
}

function MultiView() {
  return (
    <div
      style={{
        position: "relative",
        width: "100%",
        height: 480,
        background: "#1a1a2e",
        borderRadius: 12,
        overflow: "hidden",
      }}
    >
      <div
        style={{
          position: "absolute",
          top: 12,
          left: 16,
          fontSize: 13,
          fontWeight: 700,
          color: "#fff",
          opacity: 0.4,
        }}
      >
        MULTIPLE EMBEDDINGS
      </div>

      {/* Checkpoint MODEL -> Multi */}
      <Wire x1={232} y1={100} x2={450} y2={100} color="#9e6aff" />
      {/* Checkpoint COND -> Multi */}
      <Wire x1={232} y1={122} x2={450} y2={200} color="#ff9e6a" />
      {/* Loader A -> Multi */}
      <Wire x1={232} y1={282} x2={450} y2={125} color="#6aff9e" />
      {/* Loader B -> Multi */}
      <Wire x1={232} y1={395} x2={450} y2={150} color="#6aff9e" />
      {/* Multi MODEL -> KSampler */}
      <Wire x1={710} y1={100} x2={780} y2={100} color="#9e6aff" />
      {/* Multi COND -> KSampler */}
      <Wire x1={710} y1={200} x2={780} y2={122} color="#ff9e6a" />

      <Node
        title="Load Checkpoint"
        color="checkpoint"
        x={10}
        y={55}
        width={220}
        params={[{ name: "model", value: "qwen-image.safetensors" }]}
        outputs={[
          { label: "MODEL", type: "model" },
          { label: "COND", type: "conditioning" },
          { label: "VAE", type: "latent" },
        ]}
      />

      <Node
        title="Load Embedding"
        color="loader"
        x={10}
        y={220}
        width={220}
        badge="line style"
        params={[
          { name: "file", value: "line_style.safetensors" },
          { name: "strength", value: "1.0" },
          { name: "dfg_scale", value: "2.0", highlight: true },
          { name: "start_pct", value: "0.0" },
          { name: "end_pct", value: "0.5" },
        ]}
        outputs={[{ label: "EMBEDDING", type: "embed" }]}
      />

      <Node
        title="Load Embedding"
        color="loader"
        x={10}
        y={365}
        width={220}
        badge="color palette"
        params={[
          { name: "file", value: "palette.safetensors" },
          { name: "strength", value: "0.8" },
          { name: "dfg_scale", value: "0.6", highlight: true },
          { name: "start_pct", value: "0.0" },
          { name: "end_pct", value: "1.0" },
        ]}
        outputs={[{ label: "EMBEDDING", type: "embed" }]}
      />

      <Node
        title="Multi Embedding"
        color="multi"
        x={450}
        y={55}
        width={260}
        params={[{ name: "mode", value: "isolated" }]}
        inputs={[
          { label: "MODEL", type: "model" },
          { label: "embed_1", type: "embed" },
          { label: "embed_2", type: "embed" },
          { label: "embed_3", type: "embed" },
          { label: "COND", type: "conditioning" },
        ]}
        outputs={[
          { label: "MODEL", type: "model" },
          { label: "COND", type: "conditioning" },
        ]}
      />

      <Node
        title="KSampler"
        color="sampler"
        x={780}
        y={55}
        width={180}
        params={[
          { name: "steps", value: "30" },
          { name: "cfg", value: "7.0", highlight: true },
        ]}
        inputs={[
          { label: "MODEL", type: "model" },
          { label: "COND +", type: "conditioning" },
        ]}
        outputs={[{ label: "LATENT", type: "latent" }]}
      />

      <div
        style={{
          position: "absolute",
          bottom: 14,
          left: 16,
          right: 16,
          background: "rgba(74, 138, 158, 0.12)",
          border: "1px solid rgba(74, 138, 158, 0.25)",
          borderRadius: 8,
          padding: "12px 16px",
          fontSize: 12,
          color: "#90c4d4",
          lineHeight: 1.6,
        }}
      >
        <strong>Load Embedding</strong> nodes feed into the{" "}
        <strong>Multi Embedding</strong> node. Each loader carries its own DFG
        scale and denoising range. The Multi node sits where the single Embedding
        node would — between checkpoint and KSampler. Set{" "}
        <strong>isolated</strong> for true per-embedding DFG, or{" "}
        <strong>merged</strong> for faster inference.
      </div>
    </div>
  );
}

function ScaleExplainer() {
  const scales = [
    {
      name: "Strength",
      where: "Embedding / Load Embedding",
      color: "#4a9e6b",
      what: "Scales the raw token vectors before they enter the model",
      analogy: "Volume knob on an instrument before the band plays",
      icon: "1",
    },
    {
      name: "DFG Scale",
      where: "Embedding / Load Embedding",
      color: "#9e8a4a",
      what: "Isolates this embedding's measured effect, then scales that effect independently",
      analogy: "Solo a track after recording, mix it back in at any level",
      icon: "2",
    },
    {
      name: "CFG Scale",
      where: "KSampler",
      color: "#6a6aad",
      what: "Amplifies everything the prompt contributes vs an unconditional pass",
      analogy: "Master fader — turns up the whole mix at once",
      icon: "3",
    },
  ];

  return (
    <div
      style={{
        background: "#1a1a2e",
        borderRadius: 10,
        padding: 20,
        marginTop: 20,
      }}
    >
      <h3
        style={{
          fontSize: 15,
          fontWeight: 700,
          color: "#fff",
          marginBottom: 6,
        }}
      >
        Three Scales
      </h3>
      <p style={{ fontSize: 12, color: "#777", marginBottom: 16, marginTop: 0 }}>
        Each operates at a different point in the pipeline
      </p>

      <div
        style={{
          display: "flex",
          alignItems: "center",
          justifyContent: "center",
          gap: 6,
          marginBottom: 20,
          padding: "10px 16px",
          background: "rgba(0,0,0,0.2)",
          borderRadius: 8,
          fontSize: 12,
        }}
      >
        <span
          style={{
            background: "#4a9e6b",
            color: "#fff",
            padding: "2px 10px",
            borderRadius: 4,
            fontWeight: 600,
            fontSize: 11,
          }}
        >
          Strength
        </span>
        <span style={{ color: "#555" }}>→ scales tokens →</span>
        <span style={{ color: "#666" }}>tokens enter DiT →</span>
        <span
          style={{
            background: "#9e8a4a",
            color: "#fff",
            padding: "2px 10px",
            borderRadius: 4,
            fontWeight: 600,
            fontSize: 11,
          }}
        >
          DFG
        </span>
        <span style={{ color: "#555" }}>→ isolates & scales effect →</span>
        <span
          style={{
            background: "#6a6aad",
            color: "#fff",
            padding: "2px 10px",
            borderRadius: 4,
            fontWeight: 600,
            fontSize: 11,
          }}
        >
          CFG
        </span>
        <span style={{ color: "#555" }}>→ amplifies full output</span>
      </div>

      <div style={{ display: "flex", gap: 12 }}>
        {scales.map((s, i) => (
          <div
            key={i}
            style={{
              flex: 1,
              background: "rgba(0,0,0,0.2)",
              borderRadius: 8,
              padding: 14,
              borderLeft: `3px solid ${s.color}`,
            }}
          >
            <div
              style={{
                fontSize: 14,
                fontWeight: 700,
                color: s.color,
                marginBottom: 4,
              }}
            >
              {s.name}
            </div>
            <div
              style={{
                fontSize: 10,
                color: "#777",
                marginBottom: 8,
                textTransform: "uppercase",
                letterSpacing: 0.5,
              }}
            >
              {s.where}
            </div>
            <div
              style={{
                fontSize: 12,
                color: "#ccc",
                lineHeight: 1.5,
                marginBottom: 10,
              }}
            >
              {s.what}
            </div>
            <div
              style={{
                fontSize: 11,
                color: "#888",
                fontStyle: "italic",
                borderTop: "1px solid rgba(255,255,255,0.05)",
                paddingTop: 8,
              }}
            >
              {s.analogy}
            </div>
          </div>
        ))}
      </div>
    </div>
  );
}

function NodeReference() {
  return (
    <div
      style={{
        background: "#1a1a2e",
        borderRadius: 10,
        padding: 20,
        marginTop: 16,
      }}
    >
      <h3
        style={{
          fontSize: 15,
          fontWeight: 700,
          color: "#fff",
          marginBottom: 16,
        }}
      >
        Node Reference
      </h3>
      <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 16 }}>
        <div
          style={{
            background: "rgba(0,0,0,0.15)",
            borderRadius: 8,
            padding: 14,
            borderTop: `3px solid ${NODE_COLORS.embedding.border}`,
          }}
        >
          <div
            style={{
              fontSize: 14,
              fontWeight: 700,
              color: NODE_COLORS.embedding.border,
              marginBottom: 6,
            }}
          >
            Embedding
          </div>
          <div style={{ fontSize: 12, color: "#bbb", lineHeight: 1.6 }}>
            All-in-one node for single embedding use. Loads the file, injects
            tokens into the DiT, and handles DFG internally. Drop it between
            your checkpoint and KSampler — same pattern as a LoRA node. Has
            strength, DFG scale, and denoising range built in.
          </div>
        </div>

        <div
          style={{
            background: "rgba(0,0,0,0.15)",
            borderRadius: 8,
            padding: 14,
            borderTop: `3px solid ${NODE_COLORS.multi.border}`,
          }}
        >
          <div
            style={{
              fontSize: 14,
              fontWeight: 700,
              color: NODE_COLORS.multi.border,
              marginBottom: 6,
            }}
          >
            Multi Embedding
          </div>
          <div style={{ fontSize: 12, color: "#bbb", lineHeight: 1.6 }}>
            Accepts multiple embedding inputs from Load Embedding nodes.
            Sits in the same position as the single Embedding node. The{" "}
            <strong>mode</strong> toggle controls inference cost:{" "}
            <em>merged</em> (2 DiT passes, one shared DFG measurement) or{" "}
            <em>isolated</em> (N+1 passes, true per-embedding DFG).
          </div>
        </div>

        <div
          style={{
            background: "rgba(0,0,0,0.15)",
            borderRadius: 8,
            padding: 14,
            borderTop: `3px solid ${NODE_COLORS.loader.border}`,
          }}
        >
          <div
            style={{
              fontSize: 14,
              fontWeight: 700,
              color: NODE_COLORS.loader.border,
              marginBottom: 6,
            }}
          >
            Load Embedding
          </div>
          <div style={{ fontSize: 12, color: "#bbb", lineHeight: 1.6 }}>
            Lightweight loader — only used with the Multi Embedding node.
            Loads a <code style={{ background: "rgba(0,0,0,0.3)", padding: "1px 4px", borderRadius: 3, fontSize: 11 }}>.safetensors</code> file
            and outputs an EMBEDDING with its own strength, DFG scale, and
            denoising range attached. Wire as many as you need into Multi
            Embedding.
          </div>
        </div>

        <div
          style={{
            background: "rgba(0,0,0,0.15)",
            borderRadius: 8,
            padding: 14,
            borderTop: "3px solid #666",
          }}
        >
          <div
            style={{
              fontSize: 14,
              fontWeight: 700,
              color: "#999",
              marginBottom: 6,
            }}
          >
            Upgrade Path
          </div>
          <div style={{ fontSize: 12, color: "#bbb", lineHeight: 1.6 }}>
            Start with the single <strong>Embedding</strong> node. When you
            want to stack styles, swap it out for a{" "}
            <strong>Multi Embedding</strong> node and add{" "}
            <strong>Load Embedding</strong> loaders. Same position in the
            graph, same MODEL/COND wiring — just more inputs.
          </div>
        </div>
      </div>
    </div>
  );
}

export default function App() {
  const [tab, setTab] = useState("single");
  return (
    <div
      style={{
        maxWidth: 1000,
        margin: "0 auto",
        padding: 24,
        fontFamily: "'Inter', system-ui, sans-serif",
        background: "#0d0d1a",
        minHeight: "100vh",
        color: "#e0e0e0",
      }}
    >
      <h1
        style={{ fontSize: 22, fontWeight: 700, marginBottom: 4, color: "#fff" }}
      >
        Embedding Nodes with DFG
      </h1>
      <p style={{ fontSize: 13, color: "#888", marginBottom: 20, marginTop: 4 }}>
        Differential Feature Guidance — per-embedding style control, independent
        of CFG
      </p>

      <div style={{ display: "flex", gap: 8, marginBottom: 20 }}>
        {[
          { key: "single", label: "Embedding" },
          { key: "multi", label: "Multi Embedding" },
        ].map((t) => (
          <button
            key={t.key}
            onClick={() => setTab(t.key)}
            style={{
              padding: "8px 20px",
              borderRadius: 6,
              border: "none",
              background:
                tab === t.key
                  ? t.key === "single"
                    ? NODE_COLORS.embedding.border
                    : NODE_COLORS.multi.border
                  : "#2a2a3e",
              color: tab === t.key ? "#fff" : "#888",
              fontSize: 13,
              fontWeight: 600,
              cursor: "pointer",
              transition: "all 0.2s",
            }}
          >
            {t.label}
          </button>
        ))}
      </div>

      {tab === "single" ? <SingleView /> : <MultiView />}
      <ScaleExplainer />
      <NodeReference />
    </div>
  );
}
