# Preparing images in Siril

starfield3d needs three images on the same pixel grid, plus a plate solution.
In Siril (1.4; 1.2 differs only in step 4):

1. **Stack** as usual. Keep the result **linear** (don't stretch it yet).
2. **Crop** now, and remove gradients if you like. Any crop or rotation must
   happen *before* the next steps, so all three images share one grid.
3. **Plate solve** with **Tools ▸ Astrometry ▸ Image Plate Solver**
   (Ctrl+Shift+A), or the `platesolve` command. Then save it as FITS, e.g.
   `linear.fit`: Siril stores the solution in the FITS header.
4. **Remove the stars**, still on the linear image. Use either script:
   - **StarNet.** From **Scripts ▸ Get Scripts**, enable *StarNet*
     (StarNetAstro). It needs StarNet2 2.5 or newer from
     [starnetastro.com](https://starnetastro.com), set inside the script. Tick
     **Linear data**, and under star outputs choose **Siril star layer
     (subtraction)**.
     - Command: `pyscript StarNet.py --linear --masks subtract`
     - The loaded image becomes the starless one: save it as
       `starless_linear.fit`.
     - The star layer is saved next to it as `subtract_mask_<name>.fit`.
   - **StarXTerminator** (RC-Astro, commercial). Enable the *StarXTerminator*
     script the same way and turn **Unscreen** off. The starless image replaces
     the loaded one, and the stars are saved as `stars_<name>.fit`.

   On **Siril 1.2**, use the built-in StarNet Star Removal with **Pre-stretch
   linear image** and the star mask both ticked. Its star mask (the original
   minus the starless) is the stars image.
5. **Make your finished picture** from `linear.fit` as you normally would
   (stretch, colour, saturation…). Don't crop, rotate or resample it. Save it as
   FITS or 16-bit TIFF, e.g. `final.fit`.

Then run:

```bash
starfield3d render --name mytarget --starless starless_linear.fit --stars subtract_mask_linear.fit --final final.fit --wcs-from linear.fit
```

`--wcs-from linear.fit` reads the plate solution from step 3, whether or not
the other files kept it.

## Notes

- **Linear stars, not "unscreened"**: starfield3d expects the star layer to be
  the original minus the starless (Siril's "subtraction" layer). The
  "descreen" and "Unscreen" variants are for screen blending, which
  starfield3d does itself.
- **Bit depth**: keep the linear files 32-bit float. Siril's FITS are read with
  their row order (bottom-up), so the video comes out the way Siril shows the
  image.
- **Colour**: the starless and final images can be colour or mono. A mono stars
  image is fine.
