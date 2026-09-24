import { app } from "../../scripts/app.js";

function readableReport(value) {
    try {
        const report = JSON.parse(value);
        if (!report.model || !Array.isArray(report.branches)) return value;
        const lines = [
            `Model: ${report.model.family}`,
            `Variant: ${report.model.variant}`,
            `Text CFG: ${report.text_cfg}    Concept gain: ${report.gain}`,
            `Mix: ${report.mix_mode}`,
            `Predictions per step: ${report.prediction_branch_count}`,
            `Positive conditioning checked: ${report.conditioning_checked ? "yes" : "no"}`,
            "",
        ];
        for (const entry of report.embeddings ?? []) {
            lines.push(`Slot ${entry.slot}: ${entry.source_name}`);
            lines.push(`Strength ${entry.strength} · ${entry.num_tokens} tokens`, "");
        }
        for (const warning of report.warnings ?? []) lines.push(warning, "");
        return lines.join("\n").trim();
    } catch {
        return value; // Preserve diagnostics from older or newer backend versions.
    }
}

// Only our report node is extended. No global event listeners or core patches.
app.registerExtension({
    name: "kef.embeddingDiagnostics",
    beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name !== "KEFModelEmbeddingInfo") return;
        const onExecuted = nodeType.prototype.onExecuted;
        nodeType.prototype.onExecuted = function (message) {
            const result = onExecuted?.apply(this, arguments);
            if (!Array.isArray(message?.text)) return result;
            let widget = this.widgets?.find((item) => item.name === "kef_report");
            if (!widget) {
                const textarea = document.createElement("textarea");
                textarea.className = "comfy-multiline-input h-full w-full";
                textarea.readOnly = true;
                textarea.setAttribute("aria-label", "KEF model and embedding diagnostic report");
                textarea.style.fontSize = "14px";
                textarea.style.lineHeight = "1.4";
                widget = this.addDOMWidget("kef_report", "STRING", textarea, {
                    serialize: false,
                    getValue: () => textarea.value,
                    setValue: (value) => { textarea.value = value; },
                    getMinHeight: () => 160,
                });
                // Keep native ComfyUI colors, keyboard focus and scrolling.
                this.setSize([Math.max(this.size[0], 380), Math.max(this.size[1], 380)]);
            }
            widget.value = message.text.filter((text) => typeof text === "string").map(readableReport).join("\n");
            this.setDirtyCanvas(true, true);
            return result;
        };
    },
});
