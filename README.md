# Biliary registration and respiratory frame selection

Research code for a paired comparison of first hepatic hilum (FHH) and T12 registration in MRCP–DSA fusion guidance. [中文操作说明](GUIDE_ZH.md)

This release adapts the earlier TRE and diaphragm-tracking utilities. The paired summary and deterministic frame selection are reproducibility tools. Validate them against the study records before describing this release as the exact software used in a publication. No clinical data or published patient results are distributed.

## Quick start

Use a clean Python 3.10 environment. Run from the repository root. The demo creates a new directory and refuses to overwrite it.

```bash
python -m pip install -r requirements.txt
python -m unittest -v
python demo.py
python paired_tre.py demo --out demo/results.csv
python respiration.py --video demo/motion.avi --roi 180,120,100,64 --reference-roi 650,300,100,64 --down-is-caudal --output demo/frames
```

The synthetic cine contains moving texture and a fixed control. Expect a mid-excursion proxy near frame 30, end-inspiration near 15 and end-expiration near 45. Zero-based frame numbers refer to decoded frames. These checks validate arithmetic and synthetic translation only.

## 3D biliary target registration error

Use original MRCP and **post-catheterization CBCT cholangiography (CBCT2)** before substantial decompression. The independent validation targets are P1 (hepatic duct confluence), P2 (right hepatic duct bifurcation) and P3 (left hepatic duct bifurcation). Do not fit a transform to these points. Both methods must use identical pairs for each reader.

For each method, let T be the saved 4 × 4 physical point transform. With p on MRCP and q on CBCT2, the error in mm is `norm((T @ [px,py,pz,1])[:3] - q, 2)`. The code checks finite coordinates, a common RAS or LPS convention, rigid rotation and homogeneous form. Verify the actual target scan, geometry, direction, origin, units and absence of parent transforms yourself. Input declarations cannot establish correspondence or blinding.

### Inputs

1. Start with the synthetic JSON examples or export native 3D Slicer Markups. Copy the manifest for each reader, enter the actual control point labels and paths relative to that manifest, use distinct reader IDs and a common anonymous case ID. Confirm both geometries before setting the flags to true. The prepare command converts physical RAS/LPS to LPS.
2. Supply fixed **MRCP to CBCT2** matrices in the same coordinate convention. The optional REG importer is limited to compatible DICOM series and single rigid matrices per source frame with matching image references. Verify the resulting mapping independently. Never copy an ITK resampling matrix without resolving direction and rotation center.
3. For paired analysis, each case folder must contain reader1.json, reader2.json and transforms.json. All three require matching case_id and target set to CBCT2. Add these fields to REG output after checking the scan. The demo generates working examples.

```bash
python tre.py prepare --manifest reader1_manifest.json --output case01/reader1.json
python tre.py prepare --manifest reader2_manifest.json --output case01/reader2.json
python tre.py extract-reg --mrcp-dir MRCP --cbct-dir CBCT2 --fhh-reg FHH.dcm --t12-reg T12.dcm --output case01/transforms.json
# Verify and add case_id and target to the transform file before running the next command.
python paired_tre.py case01 case02 --out results/paired.csv
```

The CSV contains 12 individual errors per case, reader means, landmark means across readers and one patient mean per method. Use patient_mean for paired comparisons. Keep reader_mean for interreader analyses. Do not treat separate landmarks as independent patients. With one reader use the command below and report the result as a single reading.

```bash
python tre.py compute --points examples/points.synthetic.json --transforms examples/transforms.synthetic.json --output single.json
```

## Respiratory frame selection

Use a frontal, unoverlaid cine with stable projection, table position and visible right hemidiaphragm. Restrict the interval to adequate duct opacification and one representative complete cycle when possible. Confirm that inferior is down. Without ROI arguments draw the right dome boundary and then a stationary vertebral patch. Avoid labels and instruments. Press Enter after each selection.

```bash
python respiration.py --video cine.avi --down-is-caudal --output review01
python respiration.py --video cine.avi --down-is-caudal --start 10 --stop 90 --baseline-frame 38 --output review02
```

- Tracking uses normalized template correlation in a 1024-pixel-wide preview and subtracts vertical vertebral translation. ROIs use x,y,width,height at preview scale. Defaults include a 55-pixel search radius, 0.85 correlation threshold and 3-pixel peak prominence. These are adjustable implementation settings, not clinically validated cutoffs.
- The script interpolates the quality-screened trace onto a regular time grid, smooths it with a Savitzky–Golay filter and identifies interior extrema. Among consecutive opposing extrema with adequate continuity, it chooses the largest excursion. Inspect for clipping, drift, contrast changes and inconsistent cycles. No reliable pair means no triplet.
- Caudal and cranial extrema are end-inspiration and end-expiration candidates. **Quiet breathing spans both phases.** The default mid-excursion frame is only a position proxy. Use --baseline-frame for a separately confirmed quiet baseline in the same interval. Review all three frames and use identical frames for both registration methods.
- Outputs include keyframes.csv, three unannotated full-resolution PNGs, candidate_frames.csv, motion_trace.csv, motion_quality.png and settings.json. Times are decoder timestamps. Frame indices are zero-based and --stop is inclusive. The trace is in preview pixels. This utility does not measure 2D registration error, respiratory flow or physical diaphragm excursion.

Use a new output directory for each run. Keep source files, metadata and all generated images private. Never publish clinical images without appropriate review. The included ignore rules limit Git tracking to release files. Review staged files before publication. The original TRE utility includes an MIT license. Confirm rights and institutional requirements before releasing the combined code.
