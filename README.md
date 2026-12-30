# SBCODE ACE-Step

Note that there is quite a particular way of using these nodes, so do watch my tutorial videos.

Creating Music Stems using ACE-Step 1.5 Extract - [https://youtu.be/Da1Ezcz7v18](https://youtu.be/Da1Ezcz7v18)

[![](./docs/{194F7477-2578-4DFE-B554-9C853651A7CF}.png)](https://youtu.be/Da1Ezcz7v18)

## **ACE-Step 1.5 Extract**

![](./docs/{A6D643E4-EF7D-4851-B14C-BC386FACC085}.png)

- separates a selected instrument track from input audio.

## **Synchronized Audio Preview**

![](./docs/{F3EC42A0-DCF4-43E0-A958-F11D756D62DA}.png)

- displays audio in a waveform player, with synchronized playback and seeking, and passes the same audio through its `audio` output.
- Preview nodes share a Web Audio transport: pressing Play on
  any node starts all loaded previews together, and seeking or pausing controls
  the group.
- Each preview has an **M** mute toggle and a **S** solo toggle;
- The **N** toggle peak-normalizes playback to -1 dBFS and normalizes the node's
  audio output on the next graph run. When enabled, **Save FLAC** also saves a
  normalized copy.
- Saved previews go to ComfyUI's `output/audio` folder with an
  automatically incremented `stem_N.flac` filename.

## **Merge Audio (Multi-Input)**

![](./docs/{A56F4151-B4CB-4500-958A-86A0DEDF5A5A}.png)

- Mixes two or more audio tracks with the same add, mean, subtract, and multiply methods as ComfyUI's Merge Audio node.
- Connect the last available audio slot to reveal another; mean averages all
  connected tracks equally.

## Required Models

Download these models and place into the correct folders.

- [acestep_v1.5_xl_base_bf16.safetensors](https://huggingface.co/Sean-Bradley/ComfyUI/tree/main/models/diffusion_models) (9.97 GB)
- [qwen_0.6b_ace15.safetensors](https://huggingface.co/Sean-Bradley/ComfyUI/tree/main/models/text_encoders) (1.1 GB)
- [qwen_4b_ace15.safetensors](https://huggingface.co/Sean-Bradley/ComfyUI/tree/main/models/text_encoders) (8.38 GB)
- [ace_1.5_vae.safetensors](https://huggingface.co/Sean-Bradley/ComfyUI/tree/main/models/vae) (337 MB)

```text
📂 ComfyUI/
├── 📂 models/
│   ├── 📂 diffusion_models/
│   │   └── acestep_v1.5_xl_base_bf16.safetensors
│   ├── 📂 text_encoders/
│   │   ├── qwen_0.6b_ace15.safetensors
│   │   └── qwen_4b_ace15.safetensors
│   └── 📂 vae/
│       └── ace_1.5_vae.safetensors
```

## Example Usage

![](./docs/{6053C75D-ECAF-45FD-8829-4FECB1BD2541}.png)

## SBCODE ACE-Step Custom Node Install

Install the SBCODE ACE-Step custom node using the classic manager,

![](./docs/{E7A95C6E-43A5-4322-9FE0-8C1FF161ABF5}.png)

Or using the newer Nodes Manager,

![](./docs/{833DE6C3-A69E-4FA4-9CF7-1EF16553356F}.png)

Or install using your command/terminal prompt.

1. Navigate to your `ComfyUI/custom_nodes` folder.
2. Run,
   ```bash
   git clone https://github.com/Sean-Bradley/SBCODE-ACE-Step.git
   ```
3. Restart ComfyUI

## Tips

Start with `Steps:2`, `CFG:2.0`

Try `Steps: 6, 8, 12, 15, 20`

Try `CFG: 2.0, 3,0, 4.0, 5.0, 6.0`

Try `Seed 1, 2, 3` if pronunciation seems strange in parts.

Technique is Trial & Error.

Sometimes, it's just not possible to get the instrument or voice accurately.

Do the best you can and then save the `.flac` and edit in your favourite audio editing/mixing software.

And, I should have mentioned, you need a good GPU. I developed this using an RTX 5070.
