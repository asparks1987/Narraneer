# Security

## Supported versions

Only the latest 4.x release gets fixes. 3.x is unsupported.

## Reporting

Use the "Report a vulnerability" button on the repository's Security tab (GitHub private
vulnerability reporting). Don't open a public issue for anything you think is exploitable. You
should hear back within a week.

## What counts

KokoroHF is a desktop app that reads files you give it. The parts worth a second look:

- `.tbaw` project bundles are zip files from anywhere. `kokoro_hf/qt/project.py` refuses
  absolute, drive-relative, `..` and symlink entries before extracting, and refuses a bundle
  carrying a `.pt` voice file unless `torch >= 2.6`. A way past either of those is a bug we want
  to hear about.
- Voice, preset, mix and reference names come from the GUI and end up in file paths. Every
  resolver sanitizes with `os.path.basename()`. A name that escapes its directory is a bug.
- Text input: `.txt`, `.pdf` (`pypdf`) and `.epub` (`ebooklib` + BeautifulSoup) go through
  `kokoro_hf/engine/text_extraction.py`.
- The Audio8 TTS and ASR models load from Hugging Face with `trust_remote_code=True`. That's a
  property of those models, not something the app can turn off; the desktop currently resolves their current revision. Both Space workers pin the Audio8 TTS revision.

Out of scope: anything that needs the attacker to already run code as your user, and denial of
service by feeding the app an enormous document.


## Configure a private renderer

Open **Options > Hugging Face Space** and enter a Space name in your own account.
For an already deployed private Space, start with a dedicated token scoped to
reading that Space and the account access needed for the identity check. Setup
needs Space write access only when creating or uploading the worker. Prefer a
separate provisioning token, then reconnect with a narrower runtime token and
revoke the provisioning token if you no longer need it.

The Windows application stores the credential in Windows Credential Manager.
**Disconnect** removes the saved desktop credential. Revoke the token in
Hugging Face if it has been shared or exposed. The CLI can use a separate Hub
login stored by the Hugging Face CLI.

Set Space visibility to **Private** and restrict membership to people you trust.
Upload only the five worker files listed in the deployment instructions. Never
add a personal access token to the worker repository or Space secrets. Cloud
renders send text, a reference WAV, and its transcript to your Space. Gradio
temporarily caches uploaded and generated files. Choose **Local** for projects
whose text and audio you want to keep on your computer.
