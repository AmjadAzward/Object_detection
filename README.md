<div align="center">

![Detectify — Object detection with YOLOv8n](assets/banner.svg)

[![Live on Vercel](https://img.shields.io/badge/Live_on-Vercel-111827?style=for-the-badge&logo=vercel)](https://detectify-amjad.vercel.app)
![YOLOv8n](https://img.shields.io/badge/YOLO-v8n-7042DB?style=for-the-badge)
![ONNX Runtime](https://img.shields.io/badge/ONNX-Runtime_Web-2453CF?style=for-the-badge)
![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-008774?style=for-the-badge&logo=opencv&logoColor=white)

**Detectify marks objects in photos, videos, and live camera feeds with bounding boxes, labels, and confidence scores.**

[Live demo](https://detectify-amjad.vercel.app) · [Open in Colab](https://colab.research.google.com/github/AmjadAzward/Object_detection/blob/main/Object%20Detection.ipynb) · [Run locally](#run-locally)

</div>

## Try Detectify

Open the demo and choose a photo or use the street scene provided. Move the confidence slider to hide weaker predictions or reveal more candidates. The sample uses saved YOLOv8n results. Your first upload or camera session downloads the model and runtime. Media stays in your browser.

- **Choose video** opens a browser-compatible video and records the annotated playback. Keep the tab active, then select **Download annotated video** when playback finishes. **Stop** saves a partial clip.
- **Use camera** starts live detection after you grant permission. Select **Record**, then **Finish recording** to save a clip. **Stop** releases the camera.

Exports are silent WebM or MP4 files depending on browser support. Detection samples frames at the speed your device can process, so fast motion may be missed. Short clips work best because recordings are held in memory.

| Version | What you can do |
| --- | --- |
| Browser | Detect objects across 80 COCO classes using YOLOv8n and ONNX Runtime Web. |
| [Python notebook](Object%20Detection.ipynb) | Annotate images and videos, capture webcam snapshots in Colab, and experiment with training on COCO128. |

## Run locally

Install Node.js and Python 3, then run these commands from the repository root.

```sh
npm ci
npm run build
python3 -m http.server 8000 --directory public
```

Open [localhost:8000](http://localhost:8000). Vercel runs the same build and serves the `public` folder.

## Credits

[Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics) · [ONNX model export](https://huggingface.co/salim4n/yolov8n-detect-onnx) · [Sample photo](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/assets/bus.jpg)
