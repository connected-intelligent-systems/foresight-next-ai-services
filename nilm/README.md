# Nonintrusive load monitoring

## Model weights

The model weights and scalers are not included in this repository or in the
image. If you need them, please contact Muhammad Muaz
<muhammad.muaz@dfki.de>.

You will receive one archive, `models_data.tar.xz`, with all models and scalers.

1. Save the archive in the `nilm` folder of this repository.
2. Unpack it there. Run this from the repository root:

   ```sh
   tar -xf nilm/models_data.tar.xz -C nilm
   ```

3. Check that the files are in exactly these places:

   ```text
   nilm/
   ├── models/
   │   ├── 5_Dishwasher/best_acc_model.pth
   │   ├── 5_Fridge-Freezer/best_acc_model.pth
   │   ├── 5_Kettle/best_acc_model.pth
   │   ├── 5_Microwave/best_acc_model.pth
   │   ├── 5_TV/best_acc_model.pth
   │   ├── 5_Washing_Machine/best_acc_model.pth
   │   └── 9_.../best_acc_model.pth    (the same six folders for household 9)
   └── scalers/
       ├── SM.pkl                      (smart meter, always required)
       ├── DW.pkl
       ├── FRDFZ.pkl
       ├── KTL.pkl
       ├── MW.pkl
       ├── TV.pkl
       └── WM.pkl
   ```

Do not rename the files or folders. The service looks for these exact names and
does not start if the files it needs are missing. The `docker run` command below
makes both folders available to the container, so you do not need to rebuild the
image after adding them. Git ignores the archive and both folders.

Only load model and scaler files from a trusted source.

## Build and run

Run from the repository root. Skip the build if you already ran
[build-images.sh](../README.md).

```sh
image=localhost/foresight-next-ai-services/nilm:0.3.0
docker buildx build --load -f nilm/Dockerfile -t "$image" .
docker run --rm -e APPLIANCE=DW -e hid=5 -p 127.0.0.1:8000:8000 \
  -v "$PWD/nilm/models:/app/models:ro" \
  -v "$PWD/nilm/scalers:/app/scalers:ro" "$image"
```

From a second terminal in the same directory, wait for `/health` to return
`{"status":"ok"}` and submit the example.

```sh
curl -fsS http://127.0.0.1:8000/health
curl -fsS -H 'Content-Type: application/json' --data-binary @nilm/input.json \
  http://127.0.0.1:8000/predict
```

The example estimates dishwasher power for household 5. Set `hid` to `5` or
`9` and `APPLIANCE` to `DW` (dishwasher), `FRDFZ` (fridge-freezer), `KTL`
(kettle), `MW` (microwave), `TV` or `WM` (washing machine).

Send a JSON array of measurements with ISO 8601 `time` and power `value`
in watts. Use the [sample input](input.json) for a complete window. The
response contains a time series with the same fields for the selected appliance.
See also the [example notebook](example_test.ipynb).
