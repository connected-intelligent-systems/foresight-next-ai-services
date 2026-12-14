# Models, examples and dependencies

The [MIT license](LICENSE) covers the original project code. Dependencies retain
their own licenses. Review the exact build and assets before redistribution.

## Model and sample provenance

| Service | Files and source | License information |
| --- | --- | --- |
| NILM | DFKI [models_data.tar.xz](https://cloud.dfki.de/owncloud/index.php/s/rB35AkfBsb8n275/download?path=%2F&files=models_data.tar.xz), 12 PyTorch models and 7 scalers | DFKI project assets. The working assumption is the repository's MIT license. The archive contains no separate license statement. Confirm this assumption with the rights holder before redistributing the archive or an image containing it. |
| Load forecasting | `load-forecasting/models/DartsTFTAdapter/`, bundled model and checkpoint | No separate model license file in this checkout. |
| Wakeup detection | `wakeup-detection/res/wu_stage1_cnn.h5` and `wu_stage2_gru.h5` | No separate model license file in this checkout. |
| Examples | `load-forecasting/sample_data/`, `nilm/input.json`, `nilm/example_test.ipynb` and wakeup example CSV and JSON | Examples stay outside the images. No separate dataset license file in this checkout. |

The NILM Dockerfile verifies SHA-256
`39b83984bb49179d96c047a07e2d33e6955c484aabcbd9298d956685c958687a`
before extracting the DFKI archive. Only load models and pickle files from a
trusted source. Review provenance and update this digest when changing the models.

## Runtime components

- Load forecasting uses [Darts](https://github.com/unit8co/darts), PyTorch Lightning
  and XGBoost (Apache-2.0), [PyTorch](https://github.com/pytorch/pytorch) (BSD-style
  license and bundled notices), and [tqdm](licenses/tqdm.txt) (MIT and MPL-2.0).
- NILM uses PyTorch and scikit-learn (BSD-style licenses).
- Wakeup detection uses [TensorFlow](https://github.com/tensorflow/tensorflow)
  and Keras (Apache-2.0). Their wheels can include native components.
- Shared libraries include Flask, NumPy and pandas (BSD-style licenses),
  Gunicorn (MIT) and, where installed, certifi (MPL-2.0).
- GPU builds also include NVIDIA components. Check the CUDA, cuDNN and other
  component terms shipped with the selected wheels and TensorFlow base image.

See [Apache-2.0](licenses/Apache-2.0.txt) and [MPL-2.0](licenses/MPL-2.0.txt).
Each build records installed Python versions, upstream metadata and notice paths
in `/usr/share/doc/foresight-next-ai-services/python-packages.json`.
Metadata can be missing or incomplete. Consult the package files, upstream
projects, base image notices and `/usr/share/doc/*/copyright` for native and OS
components. This inventory does not enumerate every embedded library.
