# Recording the demo GIF

`demo.gif` is currently a placeholder. Replace it with a terminal recording of this script, about 60 seconds at 1200×700:

```powershell
uv run python scripts/make_demo.py demo
picasso audit demo/classifier.onnx --data demo/images --task classification --name demo
picasso bisect picasso-runs/demo --pair cpu-fp32:cpu-int8
picasso repair picasso-runs/demo --max-candidates 4
picasso report picasso-runs/demo
```

The recording should show:

1. **Audit**: the agreement table, with `cpu-int8` flipping about 35% of decisions while `cpu-fp16` agrees completely.
2. **Bisect**: the per-operator table, with `planted_conv` marked as the top local contributor and the first operator above the threshold.
3. **Repair**: `exclude-planted_conv` accepted with a significant flip-rate reduction, and the path of the patched model.
4. *(Optional)* A few seconds of `report.html` in a browser: the heatmap, the divergence-over-depth plot and the repair table.

Suggested tools:
- [Windows Terminal](https://aka.ms/terminal) with [VHS](https://github.com/charmbracelet/vhs) (`vhs demo.tape`);
- or ScreenToGif, cropped to the terminal.

Keep the file under 5 MB: 15 fps and a reduced palette are enough.
