# Installation completed

The completed package has been installed in
`/Users/tommasocolombo/Desktop/143 project/actual experiments`. Root instructions
and documentation were installed too. The original `old code/` archive is
preserved, and the partial rebuild was moved into a timestamped
`actual experiments - previous ...` folder. Run the active simulator from
`actual experiments/`.

Local verification after installation: all 83 unit/integration tests passed, and
all 135 core scenario runs completed with eight comparison plots. Mac-generated
outputs are under `actual experiments/results/mac_validation/`. All 588 original
archive files matched their pre-installation hashes. The previous partial version
is preserved in `actual experiments - previous 20261112-152010/`.

The following steps are retained for copying the package to another machine:

1. Unzip this package into a temporary folder.
2. In the existing `143 project` folder, keep `old code` unchanged. It contains
   the original simulator, toy data, tests and results moved during the earlier
   session. This download does not duplicate those files.
3. Rename the incomplete existing `actual experiments` folder to
   `actual experiments - previous` if it exists. This preserves any local changes.
4. Copy this package's `actual experiments` folder into `143 project`.
5. Copy `AGENTS.md`, `README.md` and this `INSTALL.md` into the project root,
   preserving any existing versions you have independently modified.
6. Run the commands in `actual experiments/README.md`.

The package also runs directly from its extracted location. No absolute Mac
paths are required by the simulator; source paths resolve relative to the YAML
file. The archive is not needed at runtime.
