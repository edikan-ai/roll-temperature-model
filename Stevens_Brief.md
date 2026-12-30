# Stevens, Ivens and Harper (1971): what they did, and what we take from it

Source: J. Iron and Steel Institute, January 1971, pp. 1 to 11, "Increasing work-roll life by improved roll-cooling practice".

## 1. In one paragraph

Stevens worked for BISRA (the British steel research association). The paper is about roll cooling and thermal fatigue cracking ("fire crazing"), not about heat transfer modelling. They built a full-size work roll with thermocouples in it, ran it in a production mill, recorded the temperatures, and used the records to design a better cooling header. There is no model of the cooling, no cooling coefficient, and no calculation of temperature below the surface anywhere in the paper. The only calculation is a short one for the surface temperature during contact (Appendix 2).

## 2. What they built and measured

| Item | What the paper says | Page |
|---|---|---|
| Roll | Full-scale work roll, spheroidal graphite (s.g.) cast iron | 1 |
| Mill | No. 2 roughing stand (two-high), no. 1 medium-width strip mill, BSC Tubes Division, Corby | 2 |
| Thermocouples | Two identical plugs of roll material, freeze-fitted at mid-barrel, five thermocouples each; a third plug with one thermocouple at the roll centre | 1 to 2 |
| Surface thermocouple | Chromel and alumel ribbons with mica between them, inside a split taper pin of roll material; the junction is made by grinding the roll surface | 2 |
| Depths | Surface, 0.14 in, 0.27 in, 0.75 in, and deep / centre | Fig. 4 |
| Signal | Leads along an axial hole to a slip ring and a chart recorder | 2 |

## 3. The record we use (their Fig. 4)

First slab of a rolling period, roll in the top position, original "V" jet spray header. Roll speed 12.8 rev/min (one revolution every 4.69 s). Slab at 1230 C, thickness 3.56 in to 2.75 in. Six revolutions with the slab in the stand, about 30 s in all.

What they report from it: the surface goes from about 20 C to about 500 C on each contact and back; at 0.14 in the maximum is 140 C on the sixth revolution; at 0.27 in it is 95 C; the body of the roll does not change.

Their Fig. 5 explains one revolution in words: a small rise from radiation as the surface approaches the slab, the contact rise, a fall as heat conducts inward, then a sudden fall where water running down the roll face meets the surface and boils, a minimum under the sprays, then a slight reheat from below.

Other records: Fig. 10 is a five-hour run (each slab about seven revolutions; bulk reaches about 80 C after roughly four hours). Fig. 12 shows that under the original header the surface drops 40 C below the body temperature, and 15 C under the new cooler.

## 4. Where the k and h values came from

All of it is in Appendix 2 (credited to Miss G. M. Boxall), "for the construction of Fig. 19".

**The calculation.** Roll and strip are treated as two thick slabs pressed together with a thin resisting layer (scale) between them. The layer has a conductance H. The formula gives the roll surface temperature against contact time.

**H (the contact value).** The paper says the formula "gave good agreement with the experimental measurements if two values" of H were used: H = 0.90 for the first 0.030 s of contact and H' = 0.43 afterwards, in cal/cm2/C/s. In SI that is about 37,700 and 18,000 W/m2K. So H was chosen to match their own contact measurements. It is a fitted number, not a measured one and not from a reference.

**k (conductivity).** Listed as k_R = 0.0743 cal/cm/C/s, which is 31.1 W/m K, with diffusivity 0.0904 cm2/s (9.04e-6 m2/s). The paper gives no source, no measurement and no temperature for these. They are simply listed as inputs. Strip values are listed the same way (k_S = 0.0680, diffusivity 0.0470).

**Cooling.** No coefficient for sprays or air appears anywhere.

**The paper does not say where the 31.1 came from.** It is an input to a one-off contact calculation, most likely a handbook value for the roll iron.

## 5. What the paper does not give, and what the model assumes instead

| Needed by the model | In Stevens? | What the model uses | Risk |
|---|---|---|---|
| Roll diameter | No number. Fig. 1 is a scale drawing; by its scale the barrel is roughly 12 to 15 in across, but the scale ticks are unevenly spaced | R = 0.25 m (20 in diameter), assumed | Small for the 30 s record: heat reaches only about 16 mm in 30 s, so the centre is not felt. Tests at R = 0.3 and 0.4 changed little |
| Contact time | Not stated for Fig. 4. Table II lists 398 ms as "typical" for roughing stand 2 | 0.17 s, assumed; its origin is not documented | Real. Contact time sets how much heat goes in. From the draft (0.81 in) and 12.8 rev/min, geometry gives about 0.2 to 0.3 s for a roll of 12 to 20 in |
| Spray on and off times | Only a sketch of the header position (Fig. 5) | Water from 0.34 to 1.44 s of each 4.69 s revolution | Chosen by reading the surface trace |
| Water and air temperature | Not stated | 20 C | Small |
| Depth of the "0.75 in" thermocouple | Stated as 0.75 in | 19.05 mm | The model is about 10 K too hot there |
| Cooling coefficients | None | Fitted by us: contact 14,785, water 13,572, air 1,018 W/m2K | These are our numbers, not his |

## 6. How good the fit is

With the fitted values, model minus measurement over the 30 s record:

| Trace | Mean error | Average miss |
|---|---|---|
| Surface | +3.1 K | 30 K |
| 3.6 mm (0.14 in) | -7.9 K | 16 K |
| 6.9 mm (0.27 in) | -1.0 K | 6.7 K |
| 19 mm (0.75 in) | +9.9 K | 10 K |

The surface mean error is small because large misses of both signs cancel. The average miss at the surface is 30 K, which is expected for a trace that jumps 400 K in a fraction of a second.

Our fitted contact value (about 14,800) is well below Stevens's own H (37,700 then 18,000). Part of the reason is that his contact formula has resistance on the strip side as well, and part may be the contact time we assume.
