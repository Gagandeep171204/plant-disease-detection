# Streamlit Community Cloud

Use the GitHub repository root as the working directory. Set the entry point to app/streamlit_app.py and Python to 3.12 in advanced settings. The adjacent requirements file selects checksum-pinned Linux x86-64 CPU wheels and installs the local package. The root .streamlit/config.toml limits uploads to 10 MB. See the [Streamlit deployment guide](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app).

1. Verify make check and uv run plant-disease verify-release. Inspect the model card, class guidance, actual test report and release artifacts. No credentials are required for local inference.
2. Publish the verified production directory with source, resources and package metadata to the authorized GitHub remote. Exclude Dataset, artifacts, reports, .codegraph, raw uploads, environment files and local preview checkpoints. The 38-class architectures use float32 state dictionaries. Check the chosen file size before publishing.
3. Connect Community Cloud to the reviewed branch. Never deploy app/preview.py. Confirm production starts without downloading data, development checkpoints or pretrained weights.
4. Validate a supported image, invalid upload, reset and simultaneous sessions on desktop and mobile. Check p95 latency, peak memory and cold starts in the hosting environment. Keep logs free of user content. A local CPU benchmark does not establish hosted latency.
5. Roll back by restoring the last verified source and bundle together and rebooting the app. If no previous revision is available, disable predictions until a verified release is ready.

There is no database, user history or server-side photo archive. The Streamlit server sees the image during processing. Platform networking and diagnostic logs remain subject to hosting policies.

## Continuous integration

The GitHub Actions workflow is provided as [a template](ci.yml). To enable it with workflow write access, move it to `.github/workflows/ci.yml`. Local checks run with `make check`.
