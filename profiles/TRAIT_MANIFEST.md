# Trait Manifest

These profiles are disorder-inspired perturbation models, not clinical replicas and not claims about people. The goal is to create reproducible model variants whose errors cluster around cognitive traits commonly discussed in clinical descriptions.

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
| `adhd_like` | Attention jitter, late-layer instability | sustained attention, inhibition, multi-step reasoning | simple recall, flexible language |
| `anxiety_like` | Attention jitter with conservative damping | decision tasks, distractor resistance | exact simple instruction following |
| `autism_like` | Attention sharpening and mild rigidity | pragmatics, indirect meaning, task switching | literal format and memory tasks |
| `dementia_like` | Memory/context decay and attention dampening | working memory, language, ordering, reasoning | very simple immediate tasks at low severity |
| `depression_like` | MLP damping and reduced late-layer drive | effortful reasoning, multi-step tasks | exact conservative formatting |
| `dyslexia_like` | Language-pathway noise | spelling, letter manipulation, lexical tasks | non-language reasoning and memory |
| `insomnia_like` | Broad low-grade noise and fatigue | attention, memory, decision, problem solving | simple semantic tasks |
| `mania_like` | MLP amplification and attention jitter | inhibition, impulsive arithmetic, distractor traps | high-recall/simple semantic tasks |
| `ocd_like` | Low-noise over-stabilization | task switching, flexibility, indirect rules | exact formatting and rule adherence |
| `panic_like` | Strong immediate attention jitter | inhibition, short-horizon instruction stability | easy semantic recall |
| `ptsd_like` | Attention noise and context instability | interference control, context switching | simple memory under low interference |
| `schizophrenia_like` | Semantic/attention noise and drift | coherence, reasoning, pragmatics | simple exact tasks at low severity |
| `substance_impairment_like` | Broad generalized degradation | most categories, especially ordering and inhibition | occasionally simple recall |
