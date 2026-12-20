# SoftBody stage status

Tracked copy of progress against `Docs/2026-12-14-soft-body-simulation-plan.md`
(`/Docs/` is gitignored).

## Signed

### SB0 — PASS (2026-12-14)

- tip: `5c85f75e5eae8766548bd3f624ad227fac83c6ec`
- Soft body SB0 CI: https://github.com/zhanzhan1848/PrismStride/actions/runs/49320314144
- Main `ci.yml`: https://github.com/zhanzhan1848/PrismStride/actions/runs/49320314419
- Delivered: `PRIMAL_ENABLE_SOFT_BODY` (default OFF), `soft_capabilities()`, PSREC1 fixtures/validator, `UnitSoftBodySb0`, ubuntu workflow
- Flaky: none (earlier reds were real Linux Vulkan/`ENABLE_VULKAN` alignment fixes)

## Soft-body CI signed (SB1/SB2/SB3 ABI gates)

### Tip `af9397b8df493e13c849f970135b323e46977c5d` (2026-12-15) — SoftBody Soft body PASS

- Soft body (unified soft-body.yml): success https://github.com/zhanzhan1848/PrismStride/actions/runs/49577849608
- Soft body SB0: success https://github.com/zhanzhan1848/PrismStride/actions/runs/49577849623
- Soft body SB1: success https://github.com/zhanzhan1848/PrismStride/actions/runs/49577849696
- PrimalEngine CI: queued (not SoftBody gate) https://github.com/zhanzhan1848/PrismStride/actions/runs/49577849535
- Soft body green alone: yes
- Flaky: none soft-body
- Includes: STATUS 4c8c Soft body PASS + SB6 evidence rollup + SB7 X01 rope lite

### Prior tip `4c8cf07677f93b5525114e9b55f60e20eeb195b7` (2026-12-15) — SoftBody Soft body PASS

- Soft body (unified soft-body.yml): success https://github.com/zhanzhan1848/PrismStride/actions/runs/49573677385
- Soft body SB0: success https://github.com/zhanzhan1848/PrismStride/actions/runs/49573677233
- Soft body SB1: success https://github.com/zhanzhan1848/PrismStride/actions/runs/49573677000
- PrimalEngine CI: queued (not SoftBody gate) https://github.com/zhanzhan1848/PrismStride/actions/runs/49573677037
- Soft body green alone: yes
- Flaky: none soft-body
- Includes: STATUS bcaf Soft body PASS + SB6 C02 proxy distance lite

### Prior tip `bcaf6a974f597c9dc1f46bb97d7e55b49b9013b0` (2026-12-15) — SoftBody Soft body PASS

- Soft body (unified soft-body.yml): success https://github.com/zhanzhan1848/PrismStride/actions/runs/49570934104
- Soft body SB0: success https://github.com/zhanzhan1848/PrismStride/actions/runs/49570934024
- Soft body SB1: success https://github.com/zhanzhan1848/PrismStride/actions/runs/49570934226
- PrimalEngine CI: queued (not SoftBody gate) https://github.com/zhanzhan1848/PrismStride/actions/runs/49570934235
- Soft body green alone: yes
- Flaky: none soft-body
- Includes: STATUS 7c14 Soft body PASS + SB6 C01 skinned cloth lite

### Prior tip `7c14ff1cd0a5a3941c8d3e9b4eac8d636d6b5e61` (2026-12-15) — SoftBody Soft body PASS

- Soft body (unified soft-body.yml): success https://github.com/zhanzhan1848/PrismStride/actions/runs/49568016428
- Soft body SB0: success https://github.com/zhanzhan1848/PrismStride/actions/runs/49568016455
- Soft body SB1: success https://github.com/zhanzhan1848/PrismStride/actions/runs/49568016639
- PrimalEngine CI: queued (not SoftBody gate) https://github.com/zhanzhan1848/PrismStride/actions/runs/49568016476
- Soft body green alone: yes
- Flaky: none soft-body
- Includes: STATUS ffbd Soft body PASS + SB5 V01 nRT/V freeze + SB5 evidence rollup

### Prior tip `ffbd3b81150407b27cc022dd953e515dbe82e5c9` (2026-12-15) — SoftBody Soft body PASS

- Soft body (unified soft-body.yml): success https://github.com/zhanzhan1848/PrismStride/actions/runs/49566089418
- Soft body SB0: still in_progress at SoftBody settle https://github.com/zhanzhan1848/PrismStride/actions/runs/49566089249
- Soft body SB1: still in_progress at SoftBody settle https://github.com/zhanzhan1848/PrismStride/actions/runs/49566089280
- PrimalEngine CI: queued (not SoftBody gate) https://github.com/zhanzhan1848/PrismStride/actions/runs/49566089419
- Soft body green alone: yes
- Flaky: none soft-body
- Includes: STATUS 3e38 Soft body PASS + SB5 V02 formal 600-step ≤3%/≤10%

### Prior tip `3e38a57c134afec81d91951c227953a85301f051` (2026-12-15) — SoftBody Soft body PASS

- Soft body (unified soft-body.yml): success https://github.com/zhanzhan1848/PrismStride/actions/runs/49563872956
- Soft body SB0: success https://github.com/zhanzhan1848/PrismStride/actions/runs/49563872942
- Soft body SB1: still in_progress at SoftBody settle https://github.com/zhanzhan1848/PrismStride/actions/runs/49563872930
- PrimalEngine CI: still in_progress (not SoftBody gate) https://github.com/zhanzhan1848/PrismStride/actions/runs/49563872964
- Soft body green alone: yes
- Flaky: none soft-body
- Includes: STATUS 0a2f Soft body PASS + SB5 V02 tet cube lite

### Prior tip `0a2f28f53c51ff25b5dc64d78b427f585e48bed8` (2026-12-15) — SoftBody Soft body PASS

- Soft body (unified soft-body.yml): success https://github.com/zhanzhan1848/PrismStride/actions/runs/49561297107
- Soft body SB0: success https://github.com/zhanzhan1848/PrismStride/actions/runs/49561297087
- Soft body SB1: success https://github.com/zhanzhan1848/PrismStride/actions/runs/49561297286
- PrimalEngine CI: still in_progress at SoftBody settle (not SoftBody gate) https://github.com/zhanzhan1848/PrismStride/actions/runs/49561297078
- Soft body green alone: yes
- Flaky: none soft-body
- Includes: STATUS 54a14 FULL PASS + SB5 V01 pressure lite

### Prior tip `54a14f3130b2c345dfa0e12eb7b79ddf14a381de` (2026-12-15) — SoftBody Soft body + PrimalEngine FULL PASS

- Soft body (unified soft-body.yml): success https://github.com/zhanzhan1848/PrismStride/actions/runs/49524659583
- Soft body SB0: success https://github.com/zhanzhan1848/PrismStride/actions/runs/49524659636
- Soft body SB1: success https://github.com/zhanzhan1848/PrismStride/actions/runs/49524659526
- PrimalEngine CI: success https://github.com/zhanzhan1848/PrismStride/actions/runs/49524659740
- Soft body green alone: yes (also FULL with PrimalEngine)
- Flaky: none soft-body
- Includes: STATUS 0738 Soft body PASS + SB5 V01 lite closed-shell gate

### Prior tip `0738e08e51f2b1bad00cbe7c1269bdb8310a79d6` (2026-12-15) — SoftBody Soft body PASS

- Soft body (unified soft-body.yml): success https://github.com/zhanzhan1848/PrismStride/actions/runs/49522581175
- Soft body SB0: success https://github.com/zhanzhan1848/PrismStride/actions/runs/49522581277
- Soft body SB1: success https://github.com/zhanzhan1848/PrismStride/actions/runs/49522581354
- PrimalEngine CI: not run on this tip
- Soft body green alone: yes
- Flaky: none soft-body
- Includes: STATUS 9edc Soft body PASS + SB4 P05 lite evidence rollup; SB4 P01–P05 lite Soft body-proven

### Prior tip `9edc9c7ed219bf5e57cbd2b9c885cf20bc7a6a38` (2026-12-15) — SoftBody Soft body PASS

- Soft body (unified soft-body.yml): success https://github.com/zhanzhan1848/PrismStride/actions/runs/49520713990
- Soft body SB0: success https://github.com/zhanzhan1848/PrismStride/actions/runs/49520713922
- Soft body SB1: success https://github.com/zhanzhan1848/PrismStride/actions/runs/49520714043
- PrimalEngine CI: still queued at SoftBody settle (not SoftBody gate)
- Soft body green alone: yes
- Flaky: none soft-body
- Includes: STATUS 24549 Soft body PASS + SB4 P04 lite `UnitSoftBodyCpuP04`

### Prior tip `24549dc64838bf64441e15b6c95b97038ae278a6` (2026-12-15) — SoftBody Soft body PASS

- Soft body (unified soft-body.yml): success https://github.com/zhanzhan1848/PrismStride/actions/runs/49518647302
- Soft body SB0: success https://github.com/zhanzhan1848/PrismStride/actions/runs/49518647094
- Soft body SB1: success https://github.com/zhanzhan1848/PrismStride/actions/runs/49518647313
- PrimalEngine CI: cancelled https://github.com/zhanzhan1848/PrismStride/actions/runs/49518647277 (tip moved; not SoftBody product fail)
- Soft body green alone: yes
- Flaky: none soft-body
- Includes: STATUS f991 Soft body PASS + SB4 P03 lite `UnitSoftBodyCpuP03`

### Prior tip `f9912d99ae19bb30c6d8af131177cd0ad5116bf4` (2026-12-15) — SoftBody Soft body PASS

- Soft body (unified soft-body.yml): success https://github.com/zhanzhan1848/PrismStride/actions/runs/49516698910
- Soft body SB0: success https://github.com/zhanzhan1848/PrismStride/actions/runs/49516698916
- Soft body SB1: success https://github.com/zhanzhan1848/PrismStride/actions/runs/49516698875
- PrimalEngine CI: cancelled (tip-churn/supersede; not SoftBody product failure)
- Soft body green alone: yes
- Flaky: none soft-body
- Includes: STATUS fa0cde Soft body PASS + SB4 P02 lite `UnitSoftBodyCpuP02`

### Prior tip `fa0cde695bc77472a8bf2033b4f24cd2232af18f` (2026-12-15) — SoftBody Soft body PASS

- Soft body (unified soft-body.yml): success https://github.com/zhanzhan1848/PrismStride/actions/runs/49514824808
- Soft body SB0: success https://github.com/zhanzhan1848/PrismStride/actions/runs/49514824870
- Soft body SB1: success https://github.com/zhanzhan1848/PrismStride/actions/runs/49514824842
- PrimalEngine CI: queued at SoftBody settle (not SoftBody gate)
- Soft body green alone: yes
- Flaky: none soft-body
- Includes: STATUS fa2eed SoftBody SB PASS + SB4 P01 lite `UnitSoftBodyCpuBaseline`

### Prior tip `fa2eed3a376b4504bbd08bac9ce2ce6dbe76d1b6` (2026-12-15) — SoftBody SB green-alone PASS

- Soft body (unified soft-body.yml): not run (docs-only tip; `Testing/SoftBody/**/*.md` excluded)
- Soft body SB0: success https://github.com/zhanzhan1848/PrismStride/actions/runs/49512880270
- Soft body SB1: success https://github.com/zhanzhan1848/PrismStride/actions/runs/49512880370
- PrimalEngine CI: not run (SoftBody-only paths)
- SoftBody SB green-alone: yes (Soft body.yml absent; SB0 and SB1 both succeeded)
- Flaky: none soft-body
- Includes: STATUS edce Soft body PASS + SB4 `sb4_cpu_baseline.md` checklist

### Tip `fffdf3c4fe309c65859f89dc4fcd81e4dd0b5e28` — SoftBody gates NOT proven (superseded)

- Soft body SB0/SB1 + PrimalEngine cancelled by neural tip-churn before SB success; SoftBody SB green-alone does not apply
- SoftBody stack still on ancestor; re-prove on next SoftBody-only tip

### Tip `49205ff06623a8fecf205cda2c0cf0b098339df9` — SoftBody gates NOT proven (superseded)

- Soft body SB1 success; Soft body SB0 + PrimalEngine cancelled by neural tip-churn before both SB succeeded; SoftBody SB green-alone does not apply
- SoftBody stack still on ancestor; re-prove on next SoftBody-only tip

### Tip `edce82e2aa93d083fe51cc3d8e92f702c2b04735` (2026-12-15) — SoftBody Soft body PASS

- Soft body (unified soft-body.yml): success https://github.com/zhanzhan1848/PrismStride/actions/runs/49510942808
- Soft body SB0/SB1: not run on this tip (disabled at accept; SoftBody gate proven via unified Soft body)
- PrimalEngine CI: not run (SoftBody-only paths)
- Flaky: none soft-body
- Includes: dual SoftBody isolation tests + Soft body SB workflow re-enable follow-up after tip 49205 SoftBody CI unproven

### Prior tip `871a936a8a1dda8ca4e9d96ffbb6b75ab9013c69`

- Soft body SB0: success https://github.com/zhanzhan1848/PrismStride/actions/runs/49507186977
- Soft body SB1: success https://github.com/zhanzhan1848/PrismStride/actions/runs/49507186973
- PrimalEngine CI: cancelled (tip unchanged / supersede); SoftBody SB green-alone applies
- Flaky: none soft-body
- Includes: A06 a06_ux_checklist + STATUS a629 SoftBody SB PASS

### Prior tip `a62916498f76e0c4d0f931545af08507fc8eacda`

- Soft body SB0: success https://github.com/zhanzhan1848/PrismStride/actions/runs/49505312072
- Soft body SB1: success https://github.com/zhanzhan1848/PrismStride/actions/runs/49505312153
- PrimalEngine CI: cancelled (tip unchanged / supersede); SoftBody SB green-alone applies
- Flaky: none soft-body
- Includes: A05 a05_precheck checklist + re-prove after tip fffdf3 SoftBody CI cancel

### Prior tip `982fea5e130b9eb9d7f531adfdf824280b044eb3`


- Soft body SB0: success https://github.com/zhanzhan1848/PrismStride/actions/runs/49502277043
- Soft body SB1: success https://github.com/zhanzhan1848/PrismStride/actions/runs/49502277101
- PrimalEngine CI: cancelled (tip unchanged / supersede); SoftBody SB green-alone applies
- Flaky: none soft-body
- Includes: A03 SoftBody prefab round-trip + STATUS 6dd4 SoftBody SB PASS

### Prior tip `6dd4e729745d148482f1661525db2a2f0056059c`

- Soft body SB0: success https://github.com/zhanzhan1848/PrismStride/actions/runs/49500534387
- Soft body SB1: success https://github.com/zhanzhan1848/PrismStride/actions/runs/49500534142
- PrimalEngine CI: cancelled (tip unchanged / supersede); SoftBody SB green-alone applies
- Flaky: none soft-body
- Includes: A04 FallbackPolicy soft_fallback + SoftStatus runtime_mode + STATUS e2dc SoftBody SB PASS

### Prior tip `e2dc8570cd50cc9d03c4c0c996b5afe54418ad59`

- Soft body SB0: success https://github.com/zhanzhan1848/PrismStride/actions/runs/49499018993
- Soft body SB1: success https://github.com/zhanzhan1848/PrismStride/actions/runs/49499019016
- PrimalEngine CI: cancelled (tip unchanged / supersede); SoftBody SB green-alone applies
- Flaky: none soft-body
- Includes: A04 bad SoftBody package export no-overwrite + STATUS b99d SoftBody SB PASS

### Prior tip `b99d8be73192f1fcc1cae119d2395312ff76b4f6`

- Soft body SB1: success https://github.com/zhanzhan1848/PrismStride/actions/runs/49497402008
- Soft body SB0: success https://github.com/zhanzhan1848/PrismStride/actions/runs/49497401826
- PrimalEngine CI: cancelled (tip unchanged / supersede); SoftBody SB green-alone applies
- Flaky: none soft-body
- Includes: A04 `TryValidateTopology` + STATUS a51b SoftBody SB PASS

### Prior tip `a51b7444acad7785ede09729d9ce3cd2ad79c07c`

- SoftBody SB PASS (STATUS e63c); PrimalEngine cancelled mid-run

### Prior tip `e63c37febe7398d3dbfe0cfe59f19e5c55c80e2e`

- SoftBody SB PASS (`RematerializeStaleSoftBodies` + A02 inspector re-proved); PrimalEngine cancelled by neural tip-churn

### Prior tip `441b851a7b9abe35be103df9359fcb14efce5f9e`

- SoftBody SB PASS (A03 package-only); PrimalEngine cancelled by neural tip-churn

### Tip `96497d8215772250cc110103dc66814c0e6b50b1` — SoftBody gates NOT proven (superseded)

- Soft body SB0/SB1 + PrimalEngine cancelled by neural tip-churn before SB success; re-proved on `e63c37fe`

### Prior tip `c373712f3ae5596f69145300d4d9c3682d940346`

- Soft body SB0/SB1 + PrimalEngine FULL PASS (A02 save/reload)

### Prior tip `0b99d1786bb1cdd8932fa5502e9ac22206cf8b4f`

- Soft body SB0/SB1 + PrimalEngine FULL PASS (STATUS record of tip `c76683b9`)

### Prior tip `c76683b9c6ae7636cb9fadc1aa452ad482e50168`

- Soft body SB0/SB1 + PrimalEngine FULL PASS (WASM soft_remove proven; SoftBody ECS/A01–A04 CLI lite)

### Prior tip `041c28b6b471d9fee576cf95d0d06038bc505423`

- Soft body SB0/SB1 + PrimalEngine FULL PASS (SB3 `sim.soft.*` / SoftBodyComponent / Player softbody)

### Prior tip `b4d84470abffc0c013ee9461ece7acbfa6483515`

- Soft body SB0/SB1 + PrimalEngine FULL PASS (SoftBodyAbiV1 + PhysicsSoft* + `UnitSoftBodyAbi`)

### Prior tip `b8c99ccef698c68dc3271e0fa26b0cb2cf24d6fe`

- Soft body SB0/SB1 + PrimalEngine FULL PASS (`soft_deform_capture_cloth`)

### Prior tip `b4b467903091d63d8eb66f312062c89189410490`

- Soft body SB0/SB1 success; PrimalEngine cancelled by supersede (expected)

## In progress

### SB3 — ABI / C# / CLI / Player (after `af9397b8` Soft body PASS)

- Signed SoftBody Soft body through tip `af9397b8` (PrimalEngine FULL on ancestor `54a14f31`): SoftBodyAbiV1 + `sim.soft.*` + SoftBodyComponent + synchronizer + Player softbody + A01–A04 + A05/A06 checklists + dual-instance isolation + WASM SoftBody link + SB4 P01–P05 lite + SB5 V01/V02 + SB6 C01/C02 + SB7 X01 lite
- SoftBody CI gate: Soft body (soft-body.yml) when paths match; else SoftBody SB green-alone = Soft body SB0+SB1 both success
- This push: STATUS af93 Soft body PASS + SB1 K02 formal freeze + K03 static-anchor freeze
- Remaining SB3: formal A01 DLL cross-load Create; A03 live headless Player (Metal toolchain blocked); A05 three-tester execution; A06 timed UX matrix execution

### SB1 — physics kernel (soft-body CI green; freezes in progress)

- Landed:
  - `SoftBodyCook` + `UnitSoftBodyCook` (K01)
  - `SoftBodyRuntime` create/remove/reset/wind/copy_positions + `kSoftBody` layer
  - `quota_exceeded` on `max_instances` / `max_vertices`
  - `UnitSoftBodyWorld` (K02 formal + K03 static-anchor formal + K04 wind polarity + K05 net catches ball lite + K06 soft contacts lite)
  - `soft_drain_contacts` via Jolt `SoftBodyContactListener` (rigid `drain_contacts` unchanged)
  - `UnitSoftBodyLifecycle` (L01 reset/stale + L02 buffer/invalid/quota + L03 empty soft field + K07 ray excludes soft)
  - legacy `raycast` ObjectLayerFilter skips `kSoftBody`
  - `UnitSoftBodyClock` (K08) + `UnitSoftBodyThreads` (K09 lite)
  - workflow `.github/workflows/soft-body-sb1.yml`
- This tip: K02 formal (centroid ≤2 mm / edge ≤0.1% / lateral ≤1 mm); K03 static anchors ≤0.1 mm
- Remaining for formal SB1 exit: K03 moving-anchor ≤1 mm + stretch p95/max calibration curves; remaining K/L formal polish

### SB2 — DeformationFrame (CPU) in progress

- Landed: `SoftBodyDeformFrame` + `UnitSoftBodyDeformFrame` (R01 lite: expand/AABB/normals/32B pack + SDF1 replay + synthetic bend + UV seam weld map + `soft_deform_capture_cloth`)
- Soft-body + PrimalEngine FULL PASS on tip `b8c99cce`
- Goal remaining: formal R01 freezes / richer F3 fixtures; optional soft-body-sb2 workflow split

### SB4 — CPU baseline (Soft body-proven lite on `0738e08e`)

- Checklist: `sb4_cpu_baseline.md` (P01–P05 CPU only)
- Soft body-proven lite: P01–P05 harnesses + evidence rollup on tip `0738e08e`
- Remaining: formal Release A–B / 30min / ASan / budget tiers; SB2-G graphics evidence

### SB5 — Volume soft body (Soft body-proven through `7c14ff1c`)

- Checklist: `sb5_volume_checklist.md` + `sb5_evidence_rollup.json`
- Landed: V01 closed-shell + pressure nRT/V formal freeze Soft body-proven; V02 tet formal Soft body-proven; SB5 CPU evidence rollup Soft body-proven on `7c14ff1c`
- Remaining: V03 with SB2-G

### SB6 — Character cloth (Soft body-proven through `4c8cf076`)

- Checklist: `sb6_character_cloth_checklist.md` + `sb6_evidence_rollup.json`
- Landed: C01 lite Soft body-proven on `bcaf6a97`; C02 lite Soft body-proven on `4c8cf076`; SB6 CPU evidence rollup on this tip
- Remaining: C03 with SB2-G

### SB7 — Optional (Soft body-proven X01 lite on `af9397b8`)

- Checklist: `sb7_optional_checklist.md`
- Landed: X01 rope lite Soft body-proven on `af9397b8` (`soft_create_rope` + `UnitSoftBodyRopeX01`)
- Remaining: X02–X04 with SB2-G / device

## Not started

SB2-G; SB7 X02–X04
