# Sources and usage

The [AGPL-3.0 license](LICENSE) covers the project code. The demo downloads the [Ultralytics checkpoint](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8s-worldv2.pt) under its [upstream terms](https://www.ultralytics.com/license). Consult the [NVIDIA container catalog](https://catalog.ngc.nvidia.com/orgs/nvidia/containers/tensorrt) for the TensorRT image and its terms. No weights, converted detectors, compiled engines or runtime libraries are part of this distribution.

The two precision panels use [COCO128](https://docs.ultralytics.com/datasets/detect/coco128/) photographs. Each photograph remains under its original license. Image source records come from the train2017 metadata in [COCO annotations](https://s3.amazonaws.com/images.cocodataset.org/annotations/annotations_trainval2017.zip) and the corresponding Flickr pages. The renderer limits public examples to a [credited subset](model/native/credits.json). It resizes the photographs, draws predicted boxes and scores, and arranges the three outputs side by side.

- [Untitled](https://www.flickr.com/photos/roosterfarm/3573516590/) by julie, [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/).
- [Large & Small](https://www.flickr.com/photos/colinbrown/5083164728/) by Colin Brown, [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/).

Generated examples include their own attribution files. Keep the credits with the panels when sharing them. Predictions may be wrong, and changes near the score cutoff can alter which detections survive. These measurements cover image batches on one machine. They do not establish operational accuracy or video capacity.

The [spatial study](SPATIAL.md) adds a four-panel rendering of image 165. [USACE division visit to Europe District coincides with German Fasching celebrations](https://www.flickr.com/photos/europedistrict/6886413159/) by U.S. Army Corps of Engineers Europe District, [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/). Resized, padded and annotated. The published image 42 panel contains only detection geometry.
