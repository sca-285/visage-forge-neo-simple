# Visage Simple

Swap, restore and refine faces in [Forge Neo](https://github.com/Haoming02/sd-webui-forge-classic/tree/neo) and [reForge](https://github.com/Panchovix/stable-diffusion-webui-reForge), with a panel that is easier to find your way around.

This is a fork of **[Visage for Forge Neo](https://github.com/eduardoabreu81/visage-forge-neo)** by eduardoabreu81 (version 0.6.3). The swap pipeline and the models are the original's. The panel, presets, guides and checks are new (December 2026).

<p align="center"><img src=".github/images/panel.png" alt="The Visage Simple panel: the source and a test image side by side, then presets, then the settings in five tabs" width="560"></p>

> Every face in this README was generated. None of them shows a real person.

## What is different

- **Source and test image side by side**, with the result shown in place of the test image (Faces, Before, After).
- **Five focused tabs**: Main for everyday swap settings; Faces for the separate Source and Target controls; Mask for masking; Enhance for the separate Restore and Refine groups; Tools for quick fixes, preset management, models and runtime diagnostics.
- **Click the face to swap** on a test image, then **Try swap** without generating. **Last generated** loads the last picture of the tab, before any swap.
- **Presets** that you can still change by hand. The panel lists what you changed, and removing an item from that list resets it. You can save your own.
- **Match picture style** (Main tab): the new face takes its skin colour, light, shading steps and grain from the face the picture had, so it fits paintings, renders and cartoons better. It needs no checkpoint. The Art, anime preset adds a refine that redraws the eyes and lines in the style of the picture.
- **Keep from the picture** (Mask tab, or the Fantasy preset): eyes, mouth and fangs, tattoos and scars, ridges and scales, glasses, piercings and jewellery, horns. Neither the swap nor the restorer paints over them. Keeping more costs likeness.
- **Quick fixes in Tools**: tick what looks wrong and Visage Simple changes the settings and says which.
- **Checks** before you generate: no source, a face number that does not exist, how much will be downloaded.
- **Tips** alongside the setting groups, and one line that says what the next picture will get.
- Opens with pixel boost 2x and GFPGAN 1.4 at 0.6. The original's txt2img and img2img panels open with 1x and no restorer.

## Installation

1. **Extensions → Install from URL**, paste `https://github.com/sca-285/visage-forge-neo-simple`, install and restart the WebUI.
2. Open **Visage Simple** in txt2img, img2img or Extras. Models download the first time they are needed, into `models/visage`.

To use the GPU, set **Settings → Visage Simple → Device** to **GPU**. To keep the models elsewhere, use the **Models folder** setting or start with `--visage-simple-models-dir`.

### Next to the original Visage

Both can be installed. They share the downloaded models and the face models. When both are on for the same picture, Visage Simple stays out, so nothing is swapped twice. Pictures made with the original can be pasted into Visage Simple when the original is not installed.

## First swap

1. **Source controls**: add one sharp, front-facing photo above the tabs. Use **Faces** to choose source indexes or manage saved face models.
2. **Test image**: drop a picture or press **Last generated**, then click the target face to replace. Other target detection and sorting settings are in **Faces**.
3. Pick a preset and press **Try swap**. Refine is not part of the test: it runs when you generate.

| Preset | For | What it sets |
| :--- | :--- | :--- |
| Natural | most pictures | HyperSwap 1A, boost 2x, GFPGAN 0.6, match style 0.6 |
| Likeness | the strongest likeness | inswapper 128 |
| Older skin | wrinkles, stubble | HyperSwap 1C |
| Full beard | a beard on the source | HyperSwap 1C, refine 0.5, extended 40% below the jaw |
| Close-up | a face that fills the picture | boost 4x, GPEN-BFR 1024, Face boost, refine 0.45, skin texture 1 |
| Art, anime | paintings, cartoons, 3D renders | match style 1, no restorer, refine 0.4 without a second swap |
| Fantasy | tattoos, fangs, horns, odd eyes | Keep from the picture: everything |
| Black and white | black and white, strong grading | Match skin tone |

## Swap Models

<p align="center"><img src=".github/images/swap-models-v2.jpg" alt="Close-ups of the source, the generated fisherman, and the fisherman swapped with six models, each labelled with its identity score" width="900"></p>

*Same source and picture, six models, no restorer. Identity is how close the face is to the source (higher is closer). A higher number is not always the more believable picture: look at the skin and the edges too.*

| Model | Size | License | Notes |
| :--- | :--- | :--- | :--- |
| HyperSwap 1A / 1B / 1C | 384 MB | ResearchRAIL | natural, keeps expression and lighting, has its own mask |
| AlphaFace 256 | 529 MB | Non-commercial | newest, strong likeness |
| inswapper 128 (+fp16) | 529 / 264 MB | Non-commercial | strongest likeness, softer: use pixel boost 2x |
| ReSwapper 128 / 256 | 528 MB | Non-commercial | keeps more of the target |
| GHOST 1 / 2 / 3 | 491–815 MB | Apache-2.0 | the only swap model with a permissive license |
| SimSwap 256 / 512 | 210 / 228 MB | Non-commercial | |
| HiFiFace 256 | 194 MB | Unknown | keeps face shape |

**Tools → Models & runtime** lists every model with its license and whether it is downloaded, and includes model verification and runtime controls.

## API

The routes are mounted on Forge's FastAPI app:

```
GET  /visage-simple/v1/models
GET  /visage-simple/v1/facemodels
POST /visage-simple/v1/facemodels   {"name": "...", "images": ["<b64>", ...]}
POST /visage-simple/v1/swap         {"target_image": "<b64>", "source_image": "<b64>" | "face_model": "name", "options": {...}}
POST /visage-simple/v1/restore      {"image": "<b64>", "options": {"restorer": "codeformer"}}
POST /visage-simple/v1/detect       {"image": "<b64>", "classify": true}
POST /visage-simple/v1/unload
```

`options` takes the field names of [`lib_visage_simple/pipeline.py`](lib_visage_simple/pipeline.py) `Options`, for example
`{"swapper": "hyperswap_1a_256", "pixel_boost": 2, "target_indexes": "all", "restorer": "gfpgan_1.4", "report_similarity": true}`.

Visage Simple also works in `/sdapi/v1/txt2img` and `/sdapi/v1/img2img` through `alwayson_scripts["Visage Simple"].args`, in the order of `ARG_KEYS` in [`scripts/visage_simple.py`](scripts/visage_simple.py).

## Responsible Use

Face swapping can hurt real people. Only use faces you have the right to use. Do not create non-consensual intimate imagery, impersonate people or make content meant to deceive. In many places this is illegal. Label synthetic media as synthetic.

The **optional SFW filter** (**Settings → Visage Simple**) can skip or blur NSFW results, for shared machines and public demos. It is off by default and does not limit anything while it is off.

## Credits

- **[Visage for Forge Neo](https://github.com/eduardoabreu81/visage-forge-neo)** by eduardoabreu81: the whole swap, mask, restore and refine pipeline, and the example pictures
- **[Forge Neo](https://github.com/Haoming02/sd-webui-forge-classic/tree/neo)** by Haoming02
- **[InsightFace](https://github.com/deepinsight/insightface)**: SCRFD, ArcFace and inswapper
- **[FaceFusion](https://github.com/facefusion/facefusion)** by Henry Ruhs: HyperSwap and the ONNX ports of most models used here
- **[ReSwapper](https://github.com/somanchiu/ReSwapper)**, **[GHOST](https://github.com/ai-forever/ghost)**, **[SimSwap](https://github.com/neuralchen/SimSwap)**, HiFiFace and AlphaFace: the swap models
- **[GFPGAN](https://github.com/TencentARC/GFPGAN)**, **[CodeFormer](https://github.com/sczhou/CodeFormer)**, **[GPEN](https://github.com/yangxy/GPEN)** and **[RestoreFormer++](https://github.com/wzhouxiff/RestoreFormerPlusPlus)**: face restoration
- **DeepFaceLab** (XSeg), **[face-parsing](https://github.com/yakhyo/face-parsing)** by yakhyo (BiSeNet) and **[FairFace](https://github.com/joojs/fairface)**
- **[ReActor](https://codeberg.org/Gourieff/comfyui-reactor-node)** by Gourieff and **[VisoMaster-Fusion](https://github.com/VisoMasterFusion/VisoMaster-Fusion)**: the features the community asked for

Visage is an independent implementation and contains no code from these projects. It does not include any model weights. Each model downloads from its upstream host and keeps its own license, and several are for non-commercial or research use only.

## License

AGPL-3.0, the same as the original - see [LICENSE](LICENSE)
