# Foundation-PPF (Under Review)
This repository contains the official implementation of the paper **Foundation-PPF** (under review). The code provides a complete pipeline for 6D object pose estimation using a novel foundation-model and PPF hybrid approach.

## Clone the repository
```bash
git clone https://github.com/ZhangLanTao/Foundation-PPF.git
cd Foundation-PPF
```

## Environment Setup
**Recommended**: use `uv` to create the environment and install all dependencies.
```bash
uv sync
```

## Test Run

### Sample Data
We provide `sample_data` – a set of randomly selected targets from the **LM-O** dataset.  
The folder structure follows the **BOP** format.  
For the complete BOP dataset and challenge details, please visit the [BOP website](https://bop.felk.cvut.cz/).
### (Option 1) Using an IDE (vscode)
We include pre‑configured launch files and environment variables (`.vscode/launch.json`).  
Simply open the project in VSCode and run the following debug configurations in order:
1. **Render Templates**  
2. **Template Post Process**  
3. **Infer**  
4. **Visualize Result**

### (Option 2) Using the Terminal

#### Step 0: Set environment variables
```bash
export BOP_PATH='sample_data'
export PYTHONPATH="${PWD}:${PWD}/src"
```

#### Step 1: Render templates
```bash
uv run python scripts/render_template.py
```

#### Step 2: Template post‑processing
```bash
uv run python scripts/template_post_process.py
```

#### Step 3: Inference
```bash
uv run python scripts/infer.py
```

#### Step 4: Visualize results
```bash
uv run python scripts/vis_result.py
```

## Viewing Results

All outputs are saved under `./temp/` and include:
- Rendered templates
- Extracted features
- Result CSV file
- MeshLab project files for 3D visualization

You can open the MeshLab project files (`*.mlp`) directly to inspect the estimated poses overlaid on the input scenes.

## Acknowledgements
We sincerely thank the authors of the following open-source projects, as well as the broader open-source community. Their work has been invaluable in the development of this project.

[FoundPose](https://github.com/facebookresearch/foundpose).

[bop_toolkit](https://github.com/thodan/bop_toolkit).

[DINOv2](https://github.com/facebookresearch/dinov2).
