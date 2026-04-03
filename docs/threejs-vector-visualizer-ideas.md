# Three.js Embedding Vector Visualizer — ComfyUI Node Ideas

Draft ideas for a visual, interactive ComfyUI node that exposes new controllable parameters for DSCI concept embeddings beyond scalar `strength`. Each idea assumes the existing architecture: DSCI tokens concatenated onto the conditioning sequence, with attention mask extension for Qwen-Image's MM-DiT.

---

## Idea 1: Orbital Explorer

A 3D sphere where the embedding vector is shown as a point on the surface. The radius = strength (magnitude). But now you can **drag the point around the sphere** to rotate the vector while keeping its magnitude fixed.

**Controls exposed:**
- `strength` (radius) — existing parameter, now visual as distance from origin
- `azimuth` / `elevation` — two new angles that rotate the token tensor in a chosen 2D plane of the embedding space
- `plane_select` — dropdown to pick which pair of PCA-derived axes define the rotation plane

**What it looks like:** A glowing sphere with a bright dot (your embedding). Drag the dot and it traces arcs across the surface. The sphere is translucent with faint grid lines showing the principal planes. A thin line from origin to the dot shows the current vector. As you drag, a ghosted trail shows where you've been — useful for A/B comparison of nearby positions.

**Implementation hook:** Rotation is a 2D Givens rotation applied to `embedding["tokens"]` in the selected plane before the `* strength` scaling in `apply_embedding()`. Requires a one-time PCA pass over a set of reference embeddings to define meaningful planes.

---

## Idea 2: Axis Decomposer

A bar chart / equalizer-style 3D visualization where the embedding is decomposed into N orthogonal axes (via PCA on a reference set of embeddings). Each axis gets an independent slider rendered as a glowing vertical bar in 3D space.

**Controls exposed:**
- `axis_0` through `axis_n` — individual scalar weights for each principal component
- `num_axes` — how many PCA components to expose (3-8 is probably the sweet spot)
- `residual_strength` — controls the unexplained variance (everything not captured by the top-N axes)

**What it looks like:** A row of vertical neon bars floating in dark space, like a mixing desk / audio equalizer. Each bar is labeled with a semantic hint if available (e.g., "texture", "palette", "geometry" — derived from probing what each PCA axis correlates with). Dragging a bar up/down scales that component. The bars glow brighter at higher values. A small 3D preview sphere in the corner shows the reconstructed vector's position in the top-3 PCA space updating in real time.

**Implementation hook:** Precompute PCA basis from a collection of trained DSCI embeddings. At runtime, project `embedding["tokens"]` onto the basis, scale each component by its slider value, reconstruct, then pass to `apply_embedding()`. The `residual_strength` scales the orthogonal complement.

---

## Idea 3: Vector Offset Compass

A 3D compass/joystick where the center is your original embedding and you can push it in semantic directions defined by pairs of reference concepts.

**Controls exposed:**
- `offset_direction` — a 3D direction chosen by dragging a point inside a unit sphere (maps to a weighted combination of 3 predefined semantic axes)
- `offset_magnitude` — how far to push along that direction
- `axis_x_concept_pair` — e.g., "minimal → ornate" (computed as the normalized difference of two reference embeddings)
- `axis_y_concept_pair` — e.g., "warm → cool"
- `axis_z_concept_pair` — e.g., "flat → volumetric"

**What it looks like:** A translucent sphere with labeled poles (the concept pairs). Your embedding is a bright point at the center. Drag it toward any pole and the offset is applied. Axis labels float at the sphere's surface. Faint field lines show the gradient of each semantic direction. A small 2D preview grid at the bottom shows a 3x3 sample of the offset space (corners, edges, center) — if connected to a preview generator.

**Implementation hook:** Compute direction vectors as `(embed_B - embed_A).normalize()` for each concept pair. The offset is `sum(weight_i * direction_i) * magnitude`, added to `embedding["tokens"]` before strength scaling.

---

## Idea 4: Flow Timeline

A horizontal timeline showing the ODE flow trajectory of the diffusion process. The embedding's influence is visualized as a **curve** over the trajectory — you sculpt *when* during generation the style embedding has influence, not just how much.

**Controls exposed:**
- `injection_curve` — a spline with draggable control points along the timestep axis (0.0 = pure noise, 1.0 = final image)
- `early_strength` / `late_strength` — quick presets: early = structural/compositional influence, late = texture/color influence
- `curve_preset` — dropdown: "uniform" (current behavior), "front-loaded", "back-loaded", "bell curve", "custom"

**What it looks like:** A glowing horizontal ribbon representing the denoising timeline. The vertical height of the ribbon at each point = the embedding's strength at that timestep. Draggable control points (bright nodes) let you sculpt the curve. The ribbon color-shifts from blue (structural/early) to orange (textural/late) to give intuitive feedback about what kind of influence you're controlling. Below the ribbon, faint markers show key timestep milestones.

**Implementation hook:** This requires modifying the sampling loop rather than `apply_embedding()` alone. The concept tokens would need to be scaled per-step by evaluating the spline at the current timestep. In ComfyUI, this likely means a custom sampler wrapper or a hook into the model's forward pass that reads the curve and scales the concept token region of the conditioning tensor accordingly.

---

## Idea 5: Token Constellation

Visualize the individual DSCI tokens (your embedding has multiple — `tokens.shape[0]` rows) as a constellation of points in 3D space. Each token is a star. You can grab individual tokens and move them independently.

**Controls exposed:**
- `spread` — scales the distance between token positions in embedding space (token diversity)
- `per_token_strength[i]` — individual strength per concept token
- `jitter` — adds controlled noise to each token independently (explore nearby variants)
- `centroid_lock` — when on, moving one token moves all others to maintain the centroid

**What it looks like:** A cluster of glowing points (one per token) floating in 3D. Lines connect them to show the shape of the constellation. A faint sphere shows the centroid. Dragging `spread` expands or contracts the constellation. Selecting a single star and dragging it lets you warp the embedding asymmetrically. Color intensity per star = that token's individual strength. With `jitter` turned up, the stars gently wobble — each frame is a slightly different embedding variant.

**Implementation hook:** Operates directly on `embedding["tokens"]` (shape `[num_tokens, dim]`). Spread = scale the deviation of each token from the mean. Per-token strength = per-row scalar before concatenation. Jitter = add `N(0, σ)` noise per token per generation. The 3D positions are the top-3 PCA projections of the token vectors, updated live.

---

## Shared Technical Notes

**PCA basis:** Several of these ideas need a precomputed PCA basis. Ship a default basis computed from a diverse set of trained DSCI embeddings. Allow users to recompute from their own collection via a utility node (`KinamixComputeBasis`).

**ComfyUI node structure:** Each visualizer idea maps to a new node variant of `KinamixApplyEmbedding` with additional inputs. The Three.js visualization would render inside ComfyUI's node widget system (custom widget with a canvas element).

**Performance:** All vector math (rotation, projection, offset, PCA reconstruct) operates on the token tensor which is small (a handful of tokens × embedding dim). Negligible cost. The Three.js rendering is purely client-side and doesn't touch the generation pipeline.

**Composability:** These controls should stack. A user should be able to load an embedding → decompose on axes → apply an offset → sculpt a flow curve. Each node takes conditioning in, outputs conditioning out, same as current architecture.

---

# Part 2: Multi-Embedding Visualizations

When you have multiple trained DSCI embeddings — different styles, concepts, moods — the interesting question becomes: how do they relate to each other, and how do you blend/navigate between them?

---

## Idea 6: Embedding Galaxy

All your loaded embeddings plotted as labeled stars in a shared 3D PCA space. The distances between them are meaningful — nearby embeddings produce similar styles.

**What it shows:**
- Each embedding is a colored, labeled sphere. Size = token count (more tokens = bigger sphere).
- Clusters of similar styles visually group together.
- A "cursor" point (bright, draggable) represents your current working position. Drag it between embeddings to blend.
- Distance lines appear on hover showing cosine similarity between any two embeddings.
- Optional: a faint Voronoi-style mesh showing which embedding dominates each region of the space.

**Controls exposed:**
- `cursor_position` — the draggable blend point in 3D PCA space, reconstructed back to a full embedding via inverse PCA + interpolation
- `blend_mode` — "nearest" (snap to closest), "weighted" (distance-weighted average of top-K neighbors), "slerp_path" (spherical interpolation along a path through selected embeddings)
- `top_k` — how many nearby embeddings contribute to the blend
- `falloff` — how sharply influence drops with distance (sharp = mostly nearest, soft = broad blend)

**What it looks like:** A dark field of glowing points, like a star map. Connections pulse between nearby embeddings. The cursor leaves a faint trail as you drag it, and the connecting lines to nearby embeddings change thickness based on current blend weights. A small sidebar lists the active blend recipe: "style_A: 0.6, style_B: 0.3, style_C: 0.1".

**Implementation hook:** Load multiple embeddings, project all into shared PCA space. The cursor's position in PCA space determines blend weights. Reconstruct a blended token tensor as `sum(weight_i * embedding_i["tokens"])` (or SLERP for pairs). Feed the blended tensor into `apply_embedding()`.

---

## Idea 7: Interpolation Path Editor

Draw a path through multiple embeddings and scrub along it. Like a camera path in a 3D editor, but through style space.

**What it shows:**
- Embeddings as waypoints (bright nodes) in 3D space.
- A smooth spline curve connecting them in the order you choose.
- A playhead you can scrub along the path.
- Optional: auto-animate the playhead for batch generation of a style morph sequence.

**Controls exposed:**
- `path_order` — drag-reorder which embeddings the path visits
- `playhead_position` — 0.0 to 1.0 along the path
- `interpolation_type` — "linear", "slerp", "catmull-rom" (smooth spline through all waypoints)
- `loop` — connect the last waypoint back to the first
- `batch_frames` — number of evenly-spaced samples along the path for batch generation

**What it looks like:** Waypoints connected by a glowing tube that bends smoothly between them. The playhead is a bright ring that slides along the tube. As it passes near a waypoint, that waypoint pulses. The tube's color shifts gradually between the colors assigned to each embedding. A small linear timeline below mirrors the path for precise scrubbing.

**Implementation hook:** Catmull-Rom or SLERP interpolation between token tensors at each waypoint. The playhead's position evaluates the spline and produces a blended token tensor. For batch mode, sample N positions along the spline and queue N generations.

---

## Idea 8: Blend Matrix

A 2D grid where the X axis is one embedding and the Y axis is another. Each cell in the grid is a blend. Like a morphological matrix but for styles.

**What it shows:**
- A flat grid (rendered in 3D with depth/perspective). Corners are pure embeddings. Interior cells are blends.
- Hover over any cell to see the exact blend weights.
- Click a cell to select that blend as the active embedding.
- Optional: if connected to a preview generator, each cell shows a thumbnail of the result.

**Controls exposed:**
- `embedding_x` / `embedding_y` — which two embeddings define the axes
- `grid_resolution` — 3x3, 5x5, 7x7
- `selected_cell` — click to select, or type exact blend ratios
- `third_axis_embedding` — optionally add a Z axis for a 3D blend cube (navigate slices)

**What it looks like:** A luminous grid floating in space. Pure embeddings glow at the corners. The gradient between them is shown as a smooth color blend across the grid surface. The selected cell is highlighted with a bright ring. With preview thumbnails enabled, it becomes a visual map of the style space between two concepts.

**Implementation hook:** Straightforward bilinear interpolation: `blend = (1-x)(1-y)*A + x(1-y)*B + (1-x)y*C + xy*D` on the token tensors. For the 3D cube variant, trilinear interpolation with three embeddings.

---

# Part 3: Embedding → Image Influence Visualizations

This is the most exciting space. The question: can you *see* what the embedding is doing to the generated image?

The answer is yes, and MM-DiT makes it significantly easier than UNet architectures because text tokens and image tokens share the same self-attention. The attention weights between your DSCI concept tokens and the image latent tokens are right there — you just need to extract and display them.

---

## Idea 9: Attention Heatmap Overlay

After generation, extract the cross-attention scores between your DSCI concept tokens and the image tokens. Render as a heatmap overlaid on the generated image.

**What it shows:**
- The generated image with a color-coded overlay showing where the concept embedding had the most influence.
- Bright/warm regions = high attention from concept tokens. Dark/cool regions = low attention.
- Per-token breakdown: toggle to see each concept token's individual heatmap (since you may have multiple DSCI tokens, each attending differently).
- Layer selector: attention patterns differ at each transformer block — early layers handle global composition, later layers handle fine detail. Scrub through layers to see how influence evolves through the network.

**Controls exposed:**
- `layer_select` — which MM-DiT block's attention to visualize (or "averaged")
- `token_select` — which DSCI concept token to show (or "all combined")
- `opacity` — heatmap overlay transparency
- `threshold` — hide regions below a minimum attention value (reduce noise)
- `colormap` — "viridis", "magma", "hot", etc.

**What it looks like:** The generated image with a semi-transparent thermal overlay. High-influence regions glow. A slider scrubs through layers, and the heatmap morphs — you can literally watch the concept's attention travel from broad compositional regions (early layers) to fine textural details (later layers). A small 3D perspective view shows the heatmap as a topographic surface — peaks where attention is highest.

**Implementation hook:** Register a forward hook on the MM-DiT's self-attention layers. During generation, capture the attention matrix and slice out the rows corresponding to concept token positions and columns corresponding to image token positions. Reshape the image-token attention into a 2D spatial grid (matching the latent resolution), upscale to image resolution, normalize, and render as overlay. In ComfyUI, this would be a post-generation analysis node: `KinamixAttentionMap` that takes the generated image + model + embedding and runs a single forward pass with hooks to extract the maps.

---

## Idea 10: Concept Contribution Diff

Generate the same image twice — once with the embedding, once without — and visualize the difference. This directly shows "what did the embedding add?"

**What it shows:**
- Side-by-side or overlay view: base image vs. concept-applied image.
- A difference map highlighting where the embedding changed the output. Color-coded: blue = areas removed/suppressed, orange = areas added/enhanced.
- Magnitude of change shown as intensity.
- Optional: animate a crossfade between with/without to make differences pop.

**Controls exposed:**
- `view_mode` — "side-by-side", "overlay", "difference only", "crossfade"
- `diff_amplification` — multiply the diff for subtle embeddings (make small changes visible)
- `channel_mode` — "RGB combined", "per-channel", "luminance only"

**What it looks like:** Two images with a vertical wipe slider between them. Drag the slider to reveal more of either version. The difference view is a dark canvas where only the changes glow — bright splotches of color where the embedding shifted the output. In 3D mode, the difference map is rendered as a height field: peaks show where the concept had the most impact.

**Implementation hook:** This is the simplest to implement — no model hooks needed. Run two generations with the same seed: one with `apply_embedding()`, one without. Compute `abs(image_with - image_without)` per pixel. The only requirement is deterministic seeding, which ComfyUI already supports. A new node `KinamixConceptDiff` takes both images and outputs the diff visualization.

---

## Idea 11: Latent Trajectory Viewer

Visualize the denoising trajectory in latent space. Show how the embedding bends the path from noise to image compared to the baseline (no embedding) path.

**What it shows:**
- Two curves in 3D: the baseline denoising trajectory (no concept) and the concept-guided trajectory.
- Each point on the curve = the latent state at one timestep, projected to 3D via PCA.
- The divergence between curves shows where and when the embedding exerts influence.
- Animate a particle traveling along the trajectory to show the generation process in real time.

**Controls exposed:**
- `sample_steps` — how many points along the trajectory to capture (more = smoother curve)
- `show_baseline` — toggle the no-concept reference path
- `divergence_highlight` — color-code segments by how much the paths diverge at each step
- `project_dims` — which 3 PCA components to use for the 3D projection
- `playback_speed` — animation speed for the trajectory particle

**What it looks like:** Two glowing tubes spiraling through 3D space — one cool-blue (baseline), one warm-orange (concept-applied). They start at the same point (shared noise) and gradually diverge. Where they diverge most, bright connecting lines bridge the gap, showing the "force" the embedding exerts. The trajectory particle leaves a fading trail as it moves. Below, a 2D flattened timeline shows the divergence magnitude over time — peaks show the critical timesteps where the concept has the most effect.

**Implementation hook:** During sampling, capture the latent tensor at each timestep for both runs. Flatten each latent to a 1D vector, stack into a matrix (steps × latent_dim), run PCA to get 3D projections. The divergence is `||latent_concept_t - latent_baseline_t||` at each step t. This requires running generation twice (same seed) and capturing intermediates, which ComfyUI's sampler callback system supports. A new node `KinamixTrajectoryCapture` wraps the sampler and emits the trajectory data.

---

## Idea 12: Per-Token Influence Spectrogram

A time × space visualization showing how each individual concept token's influence on the image evolves across denoising steps. Think audio spectrogram but for concept influence.

**What it shows:**
- X axis = denoising timestep (noise → image)
- Y axis = concept token index
- Color/brightness = that token's total attention weight on image tokens at that step
- Horizontal bands show which tokens are active when — some may dominate early (structural tokens), others late (texture tokens).

**Controls exposed:**
- `aggregation` — "sum" (total attention per token), "max" (peak attention), "entropy" (how spread out the attention is)
- `normalize` — per-step or global normalization
- `spatial_breakdown` — click a cell to see that specific token × timestep's spatial heatmap on the image

**What it looks like:** A luminous rectangular grid — a spectrogram. Bright horizontal streaks show dominant tokens. The pattern reveals the temporal structure of your embedding: which parts of the concept "turn on" at which point in generation. Click any cell and a popup shows the spatial attention map for that token at that timestep overlaid on the partially-denoised image at that step.

**Implementation hook:** Combines the attention hooks from Idea 9 with per-step capture from Idea 11. At each denoising step, extract attention scores for each concept token, aggregate over spatial dimensions, and store. The full matrix (tokens × steps) is the spectrogram. Spatial drilldown reuses the heatmap renderer from Idea 9.

---

# Part 3 Technical Notes

**Attention extraction in MM-DiT:** Because Qwen-Image's MM-DiT uses unified self-attention (text + image tokens in the same sequence), the attention matrix contains all the cross-modal information natively. No separate cross-attention extraction needed — just index into the right rows and columns of the self-attention matrix. The concept tokens sit at known positions (appended at the end of the conditioning sequence by `apply_embedding()`), so their indices are deterministic.

**Performance considerations:** Attention extraction adds memory overhead (storing full attention matrices). For high-res generation, consider capturing attention only at selected layers or downsampling the spatial resolution of the maps. The trajectory capture requires 2× generation time (with and without concept). Both are analysis/debug tools — not meant for every generation, but invaluable for understanding and tuning embeddings.

**ComfyUI integration pattern:** The influence visualizations are best implemented as post-processing analysis nodes rather than inline modifications. A `KinamixAnalyze` node group that takes the model, embedding, generated image, and seed, then produces the various visualizations as output images/data. This keeps the generation pipeline clean and makes the analysis optional.
