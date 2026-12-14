# ForeSightNEXT AI services

Build the three inference services from source. Release **0.3.0** uses local
images by default. There is no automatic project image publication.

| Service | API | Local CPU image |
| --- | --- | --- |
| [Load forecasting](load-forecasting/README.md) | `POST /forecast` | `localhost/foresight-next-ai-services/load-forecasting:0.3.0` |
| [Nonintrusive load monitoring](nilm/README.md) | `POST /predict` | `localhost/foresight-next-ai-services/nilm:0.3.0` |
| [Wakeup detection](wakeup-detection/README.md) | `POST /estimate` | `localhost/foresight-next-ai-services/wakeup-detection:0.3.0` |

## Build and test

Run in the repository root with Bash, Docker and Buildx. Allow several GB of
disk space and network access to the base images, PyPI and PyTorch.
The NILM image does not include model weights. See
[how to request and mount them](nilm/README.md#model-weights).

```sh
./build-images.sh
python3 scripts/test-services.py
```

The script reads `VERSION`, loads CPU images for the current Docker platform
(`linux/amd64` or `linux/arm64`) and writes `.generated/images.env` plus one
Helm values file per service. The Python 3 smoke test starts each image in
isolation, waits for `GET /health` and runs a real inference request using the
bundled example. The NILM test is skipped if its model weights are missing.
See the service links for single builds and curl examples.

## GPU builds

```sh
./build-images.sh --gpu --output .generated/gpu
docker run --rm --gpus all -p 127.0.0.1:8000:8000 \
  localhost/foresight-next-ai-services/load-forecasting:0.3.0-gpu
```

GPU builds target `linux/amd64` and require a compatible NVIDIA driver and
container runtime for GPU access. Load forecasting uses the PyTorch CUDA 12.6
wheel, NILM uses CUDA 11.8 and wakeup detection uses a TensorFlow GPU base.
The CPU forecasting image uses CPU PyTorch and the manylinux2014 XGBoost
wheel to avoid pulling in NCCL. Wakeup detection uses TensorFlow 2.15.1 for
Keras 2 compatibility with the bundled models.

## Your registry and Helm

Only `--registry` pushes images. Authenticate to the destination and install
`jq`. For multiple architectures, use a Buildx builder with native workers or
emulation for both platforms. Omit `--platform` to use the builder default.

```sh
./build-images.sh --registry registry.example.org/foresight \
  --platform linux/amd64,linux/arm64 --output .generated/registry
helm upgrade --install nilm ../foresight-next-ai-charts/charts/nilm \
  -f .generated/registry/nilm.yaml --set appliance=kettle --set household=5
```

Registry output uses the digest returned by Buildx. Pass `images.env` to
[AI Tools](https://github.com/connected-intelligent-systems/foresight-next-ai-tools)
with Compose or the appropriate YAML to [AI Charts](https://github.com/connected-intelligent-systems/foresight-next-ai-charts)
0.2.0. Kubernetes nodes need access to the images. Local builds require loading
the images into the node runtime. Use separate `--output` directories to keep
multiple configurations. Run `./scripts/test-build-images.sh` for offline CLI
tests using a mock Docker command and real `jq`.

## License and credits

[MIT](LICENSE) · [Notice](NOTICE.md) · [Models and third-party notices](THIRD_PARTY_NOTICES.md)

Alexander Anisimov <alexander.anisimov@dfki.de>
and Muhammad Muaz <muhammad.muaz@dfki.de>
