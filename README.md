<!-- PORTFOLIO_VISUAL_START -->
<p align="center">
  <img src="assets/portfolio-header.gif" width="960" alt="Satellite Spatial VQA · Compare base and LoRA answers with a shuffled-image control.">
</p>
<!-- PORTFOLIO_VISUAL_END -->

# Satellite Spatial VQA

Rank-4 LoRA and visual question answering on Sentinel-2 tiles.

[Satellite imagery and pilot summary](assets/cover.webp)

## Results

10/24 correct for the base model, tuned model, and shuffled-image control. Fits a rank-4 adapter for four updates on 24 questions from RSVQA-LR. Evaluation uses 24 held-out questions from 12 tiles. An image-shuffle control probes whether the scores depend on the image. This run showed no accuracy improvement. [Recorded outputs](evidence/vqa.json)

![Animated replay of actual pilot outputs](assets/demo.gif)

## Reproduce

Use Python 3.12. The initial checkpoint download is about 500 MB.

```bash
python -m pip install -r requirements.txt
python fetch.py
python -m spatial_vqa.data
python run.py
```

See [data and model credits](DATA_SOURCES.md).
