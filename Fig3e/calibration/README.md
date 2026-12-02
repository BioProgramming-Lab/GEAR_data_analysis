# Fig3e pixel calibration

The CSV contains the X/Y image size and scale from the ZEN XML metadata of all 12 acquisitions in the original Multi-filaments CZI dataset. Each row includes its original filename and SHA-256 digest.

The eight annotation images are 4,072 × 4,072 pixels. The nine compatible 4,096 × 4,096 acquisitions (New-02 through New-10) all give **0.08631693522135424 µm/pixel** on both axes. The other three reference images are smaller and have different scales. The notebook reads the metadata table and applies the same size filter used by the original analysis.
