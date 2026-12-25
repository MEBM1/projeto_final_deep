"""Convert MMPose predictions to the OpenPifPaf format read by the looking code."""
import argparse
import json
from pathlib import Path


def convert(prediction):
    detections = []
    for instance in prediction["instance_info"]:
        keypoints = []
        for point, score in zip(instance["keypoints"], instance["keypoint_scores"]):
            keypoints.extend([*point, score])
        x1, y1, x2, y2 = instance["bbox"][0]
        detections.append({
            "keypoints": keypoints,
            # MMPose stores corners (x1, y1, x2, y2); OpenPifPaf stores (x, y, width, height).
            "bbox": [x1, y1, x2 - x1, y2 - y1],
            "category_id": 1,
            "score": instance["bbox_score"],
        })
    return detections


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="folder with the MMPose *.predictions.json files")
    parser.add_argument("output", type=Path, help="folder for the converted files")
    args = parser.parse_args()
    for path in sorted(args.input.rglob("*.json")):
        target = args.output / path.relative_to(args.input)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(convert(json.loads(path.read_text()))))


if __name__ == "__main__":
    main()
