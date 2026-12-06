# Arctic Sea Ice Lab

An interactive Arctic sea-ice simulator. The physics runs on the GPU with **WebGPU compute shaders**. The results are draped over a 3D **CesiumJS** globe in real time.

You can change the climate, then paint heat, cold or new ice onto the pack and spawn storms. The map, the stats and the seasonal-cycle chart show how the ice responds.

**Live demo:** https://imlyq123-ux.github.io/arctic-ice/ (needs a WebGPU browser)

## Run it

It's a static site with no build step. ES modules and WebGPU need it served over `http://localhost` (or https), not opened as a `file://`.

```bash
cd arctic_ice
python3 -m http.server 8765
# open http://localhost:8765
```

Any static server works (`npx serve`, VS Code Live Server, …).

**Browser:** you need one with WebGPU: Chrome or Edge 113+, Safari 26+, or Firefox 141+ on Windows. CesiumJS, the Natural Earth II imagery and the coastline data load from the jsDelivr CDN. You don't need a Cesium ion token.

On load the model spins up for 3 simulated years, so the ice pack reaches equilibrium. That takes about 1–2 s on a discrete GPU.

## What you can do

| Control | Effect |
|---|---|
| Climate scenario / air temperature offset | Shifts air temperature. The shift is ~1.6× stronger in winter than in summer (Arctic amplification). |
| Ocean heat transport | Scales the warm Atlantic and Pacific inflow that keeps the Nordic, Barents and Bering seas open |
| Wind strength | Scales the wind-driven ice drift |
| Sunlight reaching surface | Fraction of top-of-atmosphere sunlight that reaches the surface (a cloudiness proxy) |
| Snow/ice and melting-ice albedo | Controls the ice–albedo feedback |
| **Add ice / Heat / Chill** tools | Hold and drag on the globe. They only act while time is running. |
| **Storm** tool | Click to spawn a 6-day cyclone that drifts east. It drives divergent drift, warm air and ocean mixing. |
| Map layer | Natural colour, concentration, thickness, surface temperature, drift speed |
| Drift streaks | Particles advected by the modelled ice velocity |
| Hover | Probe a cell's ice cover, thickness, temperatures, drift and pressure anomaly |
| Space | Play / pause |

URL options: `?spinup=0..10` sets the number of spin-up years (default 3). `?debug` logs timings to the console.

## The model

The grid is 512 × 512 cells (~19.5 km) on a north polar stereographic projection, covering roughly 45°N to the pole. Each time step is 6 hours.

1. **Forcing** comes from analytic climatologies for air temperature (by latitude and season, plus Atlantic and Pacific warm anomalies) and daily-mean insolation. Sea-level pressure is built from the Beaufort High, Siberian High, Greenland High, Icelandic Low, Norwegian Sea trough and Aleutian Low, plus any storms you add.
2. **Dynamics** uses free drift: about 1.8% of the geostrophic wind, turned 10° to the right. Compact, thick ice resists motion, and an ice-pressure term pushes ice out of ridged areas. Volume and concentration are advected with a conservative upwind flux scheme, and land faces are closed.
3. **Thermodynamics** solves a surface energy balance for each cell: shortwave with albedo, longwave, sensible heat, and conduction through the ice with a snow-insulation proxy. That gives the surface temperature, top melt and basal growth.
4. **Ocean** is a 30 m mixed layer that exchanges heat with the air, the ice and the deep ocean. Supercooled water turns into frazil ice that closes leads, and melting ice also shrinks sideways (lateral melt).

With default settings the simulated cycle is about 5.8 million km² of extent in September and about 15.7 million km² in March. Volume runs from about 12 to 29 thousand km³. That's roughly the early-2000s Arctic. At +4 °C the September minimum falls to about 2 million km², and at +8 °C summers are ice-free.

The model is built for exploring and teaching, not for prediction. It has no snow layer, no ice-thickness distribution, no ocean circulation and only a crude rheology.

## Files

```
index.html        page layout and controls
css/style.css     UI styling
js/main.js        Cesium globe, UI wiring, main loop, tools, storms
js/sim.js         WebGPU engine: buffers, pipelines, stepping, readbacks
js/shaders.js     WGSL compute shaders (velocity, advection, thermodynamics,
                  statistics reduction, drift particles, map colouring)
js/grid.js        polar stereographic grid and land-mask rasterisation
js/chart.js       seasonal-cycle chart (extent / volume by day of year)
```

The pieces fit together like this. WebGPU computes the model state, and a colouring pass resamples it into a 1440 × 400 equirectangular RGBA image (40°N–90°N). The image is read back and used as the texture of a translucent Cesium rectangle primitive. CesiumJS draws with WebGL, so the image is handed across through a canvas.

## Data & credits

- Coastlines: Natural Earth 1:50m land, via the `world-atlas` package.
- Base imagery: Natural Earth II, bundled with CesiumJS.
