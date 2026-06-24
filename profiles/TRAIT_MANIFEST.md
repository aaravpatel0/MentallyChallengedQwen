# Trait Manifest

These profiles are disorder-inspired perturbation models, not clinical replicas and not claims about people. The goal is to create reproducible model variants whose errors cluster around cognitive traits commonly discussed in clinical descriptions.

The newer profiles use layer-banded rules. Early layers are used for token and
surface-form effects, mid layers for attention/association tradeoffs, and later
layers for context integration, planning, and instruction stability. This is
still an engineering approximation, but it is more detailed than applying one
global edit to every attention or MLP tensor.

Sources used for grounding:

- ADHD: https://www.nimh.nih.gov/health/topics/attention-deficit-hyperactivity-disorder-adhd
- Dementia/Alzheimer's cognitive testing domains: https://www.nia.nih.gov/health/alzheimers-and-dementia/alzheimers-disease-fact-sheet
- Depression: https://www.nimh.nih.gov/health/topics/depression and https://www.mayoclinic.org/diseases-conditions/depression/symptoms-causes/syc-20356007
- Schizophrenia: https://www.nimh.nih.gov/health/topics/schizophrenia
- Anxiety: https://www.nimh.nih.gov/health/topics/anxiety-disorders and https://www.who.int/news-room/fact-sheets/detail/anxiety-disorders
- Autism: https://www.nimh.nih.gov/health/topics/autism-spectrum-disorders-asd
- Dyslexia: https://my.clevelandclinic.org/health/diseases/6005-dyslexia
- Insomnia/sleep deficiency: https://www.nhlbi.nih.gov/health/insomnia and https://www.nhlbi.nih.gov/health/sleep-deprivation/health-effects

## Intended Trait Targets

| Profile | Primary Perturbation Idea | Expected Weakness Categories | Possible Preserved/Strength Categories |
| --- | --- | --- | --- |
| `adhd_like` | Q/K attention jitter plus boosted gate/up MLP association | sustained attention, inhibition, format following | associative reasoning, task switching, language flexibility |
| `anxiety_like` | Sharper Q/K monitoring with damped MLP throughput | reasoning throughput, task switching, overconstraint | error detection, detail monitoring, inhibition |
| `autism_like` | Sharpened Q/K attention and norm stability with mild MLP damping | pragmatics, flexible inference | detail tracking, format following, rule consistency |
| `dementia_like` | Context/output attention decay, late-layer decay, mild token noise | working memory, temporal ordering, context integration | simple immediate response |
| `depression_like` | Dampened gate/up MLP with slightly stabilized attention/norms | multi-step reasoning, initiative, working memory | cautious formatting, low impulsivity |
| `dyslexia_like` | Token/output language noise with preserved attention/semantic paths | spelling, letter order, format copying | conceptual reasoning, semantic control |
| `insomnia_like` | Broad fatigue/noise with limited Q/K preservation | working memory, executive ordering, multi-step reasoning | simple vigilance |
| `mania_like` | Amplified MLP and output head with attention jitter | inhibition, exact formatting, careful reasoning | verbal fluency, associative reasoning, rapid task entry |
| `ocd_like` | Over-stabilized attention, norms, and output precision | task switching, flexibility, pragmatic inference | format following, error checking, sustained attention |
| `panic_like` | High-salience Q/K attention with unstable V/O context | sustained attention, format following, multi-step reasoning | salient cue detection, fast binary choice |
| `ptsd_like` | Heightened cue sensitivity with unstable context integration | context switching, working memory, pragmatics | salient cue detection, immediate inhibition |
| `schizophrenia_like` | Associative MLP spread with unstable attention binding | reality tracking, format following, context binding | remote association, language variation |
| `substance_impairment_like` | Broad noise with mild associative disinhibition | inhibition, working memory, format following, reasoning | associative fluency |
