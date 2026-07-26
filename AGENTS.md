# Agent instructions

## Google Cloud CLI environment

This repository uses a local Google Cloud CLI installation so agents do not
depend on a machine-wide `gcloud`.

- Platform: macOS on Apple silicon (`darwin-arm64`)
- Installed CLI: Google Cloud SDK 577.0.0
- SDK location: `.tools/google-cloud-sdk`
- Repository-local CLI configuration and credentials: `.gcloud`
- Activation script: `env/activate`

Before running any Google Cloud command, start in the repository root and
activate the environment:

```sh
source env/activate
gcloud version
```

The activation script adds the local SDK to `PATH` and sets `CLOUDSDK_CONFIG`
to the ignored `.gcloud` directory. On macOS, if the repository is in an
offloaded Documents folder and the SDK contains `dataless` files, activation
falls back to the working user-local launcher at `~/.local/bin/gcloud` and its
normal user configuration. Never commit `.gcloud`, access tokens,
service-account keys, or other credentials.

Authentication is intentionally not preconfigured. If interactive user
authentication is required, ask the user to run:

```sh
source env/activate
gcloud auth login
gcloud auth application-default login
```

Set or inspect the active project explicitly rather than assuming one:

```sh
gcloud config set project PROJECT_ID
gcloud config get-value project
```

To reinstall the CLI if `.tools` is absent, run this from the repository root:

```sh
curl -fsSL https://sdk.cloud.google.com -o /tmp/google-cloud-sdk-install.sh
sh /tmp/google-cloud-sdk-install.sh \
  --disable-prompts \
  --install-dir="$PWD/.tools"
```

The SDK bundles its own Python. A macOS installer warning about failing to
install Python with `sudo` can be ignored when `gcloud version` reports
`bundled-python3-unix`.

To update the local CLI:

```sh
source env/activate
gcloud components update --quiet
```
