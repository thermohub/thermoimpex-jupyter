# PSI/Nagra TDB 2020: volume and pressure, to settle for the next release (1 Dec 2026)

ThermoFun 2.1.0 changes how volumes of species defined by a reaction are calculated. The next TDB 2020 export (GEMS3
and ThermoFun JSON) should give the effect of P in the same way as the effect of T.

## How T is handled

The effect of T comes from one place, chosen by the record:

- A substance with its own Cp method (Cp integration, HKF) is calculated directly: G, H, S at 25 C from its record, and
  the change with T from its own Cp. Its reaction is information only.
- A substance without such a method is calculated from its reaction: log K, dH and dCp at 25 C (log K 3-term
  extrapolation), and the other species of the reaction at T.

## How P is handled in ThermoFun 2.1.0

| Reaction | Substance | V of the substance |
| --- | --- | --- |
| log K only (no method in P) | own volume (`mv_constant`, HKF) | its own V; G = the reaction at the data pressure + its own V term |
| log K with dV (also 0), with or without `dr_volume_constant` | no volume method | constant V0 = (dV - sum nu_i V_i) / nu from the chain at 25 C, if every other species has a volume |
| log K without dV, or a species of the reaction without a volume | no volume method | V = 0 and G does not change with P: a link of the chain is missing, no effect of P |
| a model in P (log K model or table in P) | no volume method | dG/dP of the reaction, at T and P |
| a model in P | own volume | from the reaction; the own volume is not used (warning V2-MTH-031) |
| log K with dV (with or without `dr_volume_constant`) | own volume | its own V (warning V2-MTH-032 if dV gives another volume at 25 C) |

A gas among the reactants (CO2(g), O2(g), H2(g), ...) enters in its standard state, the ideal gas at 1 bar, as log K
has it.

## Why it matters

When the effect of P comes from a constant dV, the V of the species is (dV - sum of nu_i V_i(T,P)) / nu. The volumes
of the other species, often aqueous ions, then pass into it. A constant dCp does the same to Cp. In a cement
database exported by GEM-Selektor, the solid TACh got V = 18.55, 7.71 and 22.39 cm3/mol at three (T, P) points,
against its own 16.24.

The GEM-Selektor exporter now writes `mv_constant` and the own V on every reaction-defined solid that has its own V,
and no dV on its reaction. Under pressure this changes G of such solids (in that database up to a few kJ/mol at
1 kbar). At 1 bar G is unchanged.

## The TDB 2020 subset bundled with ThermoFun (`PsiTDB2020-subset-thermofun.json`)

- 131 reactions, all `logk_3_term_extrap`; 19 give dCp. Two give dV with `dr_volume_constant`: H2PO4- (2.562 J/bar)
  and H3PO4(aq) (4.262 J/bar); their species get a constant V (31.0 and 48.0 cm3/mol).
- 31 solids: reaction + `mv_constant` (their own V; kept). 11 more solids also have their own Cp method.
- 96 aqueous species: log K without dV, so V = 0 and G does not change with P. 10 aqueous species have HKF parameters.
- ThermoFun 2.1.0 gives no V2-MTH-030 or V2-MTH-031 for this file.

## To decide before the next release

1. One rule for each species, the same for T and for P. Either:
   - everything from the reaction (log K, dH, dCp, dV), or
   - the reaction at 25 C and 1 bar only, then T and P from the species' own Cp and V.

   For solids with a known molar volume (and Cp), the second is better.
2. Solids: every solid with a molar volume (`data-in/temperature/master-solids-volume.csv`) carries it on its own
   record with `mv_constant`. Its reaction then has no dV.
3. Aqueous species: decide, per species or for the whole database, one of these:
   - give dV (and dCp) on the reaction,
   - give HKF parameters on the species,
   - state that the data hold at the saturation pressure of water only.

   With dV on the reaction (0 is a value), the species gets a constant V0 from the chain at 25 C. Without dV, V = 0 and
   G does not change with P (an unknown volume counts as 0, as in GEMS). For V = 0 in GEMS, ThermoMatch writes
   dV = sum nu_i V_i of the records: ThermoFun takes the same record volumes in the chain, so V0 = 0 too (Al(OH)4-
   of the current release). The 2025 project 3psina25 still has dV = 0 there (from an earlier export) and needs a refresh.
4. Gases in reactions: nothing to do (standard state). Check that the gases' own records are used only as species of
   the gas phase.
5. Give T and P limits on the records, so that values outside them carry a range note.

## Checks for the export

- `thermofun.Database(file).validate()` gives no V2-MTH-030 or V2-MTH-031, except where intended.
- For every record: dG/dP = V and dG/dT = -S.
