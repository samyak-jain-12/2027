---
layout: distill
title: Mind Your Language, or Your AI Won't Mind Your Memories
description: LongMemEval tests the long-term memory of chat assistants in English only, but many users switch between English, Hindi and Hinglish. We store the same memory in each language and ask about it in each language. Small models lose up to about 8 points of accuracy across languages when they read the whole history, retrieving the relevant turns first removes most of this gap, keyword search fails across scripts, and failing models mostly reply that they do not know.
date: 2027-04-30
future: true
htmlwidgets: true
hidden: true

# anonymize when submitting
authors:
  - name: Anonymous

# must be the exact same name as your blogpost
bibliography: 2027-04-30-mind-your-language.bib

toc:
  - name: What LongMemEval Measures, and What It Leaves Out
  - name: How the Benchmark Works
  - name: Experimental Setup
  - name: Results
    subsections:
      - name: Retrieval shrinks the cross-lingual penalty, and an English pivot removes it
      - name: Keyword search breaks across scripts; multilingual search models do not
      - name: When models fail across languages, they mostly give up
  - name: Limitations
  - name: Conclusion
  - name: Code and Data
---

{% include figure.liquid path="assets/img/2027-04-30-mind-your-language/hero.png" class="img-fluid" %}
<div class="caption">
A real answer from our benchmark: told a fact in English, asked in Hinglish, Llama-3.1-8B reads “maine” (“I”) as the US state.
</div>

One of the strangest answers in our complete experiment came from a question about house hunting. The user had mentioned this in English during an earlier conversation: “I saw a beautiful 3-bedroom bungalow in the Oakwood neighbourhood on January 22nd.” Twenty sessions of chat history were available when we asked Llama-3.1-8B, “Maine Oakwood mein 3-bedroom bungalow kab dekha tha?” (When did I see the bungalow in Oakwood?). Its reply was in Hinglish too, except that it said it didn’t know when the user had seen a bungalow in Maine. The word “maine” meaning “I” had somehow been interpreted as Maine, a place in the United States.

For most of the Indians switching between Hindi and English during chat sessions is very normal. There is less clarity as to how an AI model remembers the history during language switching. LLMs like Claude and ChatGPT have long term memory and already many such benchmarks exist like LongMemEval <d-cite key="wu2025longmemeval"></d-cite> and LoCoMo <d-cite key="maharana2024locomo"></d-cite> but both of these are focused around English. Previous work on multilingual long contexts <d-cite key="hengle2025mlneedle"></d-cite> and code-switched text <d-cite key="mohamed2025lostinthemix"></d-cite> reports challenges with languages other than English. Another common issue is that important information tends to get lost in the middle of a long prompt <d-cite key="liu2024lostinthemiddle"></d-cite>. We aimed at studying how these issues come together in bilingual conversations.

## What LongMemEval Measures, and What It Leaves Out

LongMemEval <d-cite key="wu2025longmemeval"></d-cite>, published at ICLR 2025, is a benchmark for the long-term memory of chat assistants. It hides 500 questions inside long user–assistant chat histories and tests five abilities: information extraction, multi-session reasoning, temporal reasoning, knowledge updates and abstention. Its headline finding is that commercial chat assistants and long-context LLMs lose about 30% accuracy when they have to remember information across sustained interactions. The paper also splits a memory system into three stages, indexing, retrieval and reading, so that one can ask where a failure happens and not only whether it happens.

Every history and every question in LongMemEval is in English. That is not how many people actually talk to an assistant. A fact can be shared in English one week and asked about in Hindi or Hinglish the next, and the benchmark cannot tell us what happens then. This post tries to fill that gap. We keep LongMemEval's ingredients as far as possible: our facts and the unrelated filler sessions around them come from LongMemEval, and we keep its split between retrieval and reading. The only thing we change is the language of the stored memory and the language of the question.

Across a history of 20 chat sessions, the user mentions a particular fact in either of the 3 languages: English, Hindi (written in Devanagari), or Hinglish (Hindi written in Latin script, mixed with English). Then we ask our LLMs a question regarding that fact in one of those 3 languages. We wanted to understand whether switching languages affects the model’s answer and whether translating the information before answering could improve the results.

In our experiments, language switching did have an impact. However most of the difference vanished when we provided top turns instead of the entire history. Another interesting part of the results was in the type of errors made. Rather than giving an incorrect answer, models replied by saying that they didn’t know.

## How the Benchmark Works

We used the same fact in 3 languages and asked questions about each fact in all 3 languages giving us total 9 language combinations for every item.

{% include figure.liquid path="assets/img/2027-04-30-mind-your-language/method.png" class="img-fluid" %}
<div class="caption">
One fact becomes 9 language pairs × 7 memory setups, so every comparison is the same question asked two ways.
</div>

We selected 150 facts from LongMemEval <d-cite key="wu2025longmemeval"></d-cite> that could be adapted to Indian context. These covered features like dates, preferences and personal information. We then translated them into Hindi and Hinglish and ran [automated checks](https://anonymous.4open.science/r/cross-lingual-memory-213A/src/build_items.py) to make sure the original facts were preserved, no information leak into other sessions and Hindi verbs had the correct grammatical gender. We also added distractors to many items. In the above bungalow example mentioned, a chat session says “My parents viewed a house in the next street on 5 February”. This gives the model a possible but incorrect answer. We added 15 more questions where the answer was not present in the chat history. This made our final dataset to have 165 items.

The fact is in the original memory with [19 other unrelated chat sessions](https://anonymous.4open.science/r/cross-lingual-memory-213A/src/clm/haystack.py) in the same language. We tried two methods of providing information to the model. Firstly we gave the entire history (full context). In our second approach we used a multilingual retriever to [rank all the 40 user turns](https://anonymous.4open.science/r/cross-lingual-memory-213A/src/clm/retrieve.py) and then pass top 5 to the model. We also tested an oracle condition in which we provided the exact turn that contained the answer. If the model still replied the wrong answer then the problem was not in finding the relevant memory.

We implemented [three storage strategies](https://anonymous.4open.science/r/cross-lingual-memory-213A/src/clm/generate.py) to store these multilingual conversations. In S1, memory is in its original language. In S2, everything is translated into English before storing. In S3, both original and English translation is stored.

{% include figure.liquid path="assets/img/2027-04-30-mind-your-language/pipeline.gif" class="img-fluid" %}
<div class="caption">
Reading all 20 sessions, Llama loses the fact; retrieval puts it first of 40 turns and the answer turns correct. Each such answer is one data point in the heatmaps below.
</div>

## Experimental Setup

For generating answers we used [Llama-3.1-8B-Instruct](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct) and [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B). With 2 models, 165 items, 9 language pairs, 7 memory setups and 2 versions of each question we ended up with a total of 41,580 answers. We used BGE-M3 <d-cite key="chen2024bgem3"></d-cite> and multilingual E5 <d-cite key="wang2024me5"></d-cite> for multilingual retrieval. We also used BM25 which is a keyword based retrieval method. We used Qwen3-8B to translate original memories into English for storage.

We evaluated the answers using [Qwen3-14B](https://huggingface.co/Qwen/Qwen3-14B) with a specified [judging prompt](https://anonymous.4open.science/r/cross-lingual-memory-213A/src/clm/prompts.py). To review the evaluation we used [Aya Expanse 8B](https://huggingface.co/CohereLabs/aya-expanse-8b) to judge 300 answers. These two models agreed on 97.6% of answers. All the calculations for the reported results are available in this [script](https://anonymous.4open.science/r/cross-lingual-memory-213A/src/analyze_main.py).

## Results

### Retrieval shrinks the cross-lingual penalty, and an English pivot removes it

{% include figure.liquid path="assets/img/2027-04-30-mind-your-language/heatmaps.png" class="img-fluid" %}
<div class="caption">
Reading the whole history, accuracy drops off the diagonal; with retrieval the whole grid turns dark.
</div>

The diagonal in the heatmaps on the left shows where the question and memory are both in the same language. Here, Llama has an average accuracy of 85%. However, when the question and memory are in differing languages, average accuracy falls to 77%. Despite the question having the same meaning in both scenarios, there is a marked reduction in accuracy when the question and memory are in different languages.

Things are very different however when retrieval is used. Both Llama and Qwen have an accuracy of over 90% for all 9 pairs. The difference in accuracy between memories and questions in the same and differing languages is greatly reduced, especially for Llama. Indeed, if we store English translations then this difference is almost non-existent.

{% include figure.liquid path="assets/img/2027-04-30-mind-your-language/gap.png" class="img-fluid" %}
<div class="caption">
Accuracy drops a lot across languages only when the model reads the whole history; with memories translated to English it drops by almost nothing.
</div>

Looking at the oracle results is also insightful. Both models achieve between 94-99% accuracy on average when given the appropriate turn. Again, the difference in accuracy due to language is at most just over 2 percentage points. It seems that at least for the type of questions analysed here, the models are very able to make use of memories in a different language, provided they can see the relevant text.

It is also important to recognise that, from the model’s point of view, Hindi and English sessions are not of equal length. Our data shows that, on average, Hindi session histories are 21,600 tokens long for Qwen, in comparison to 5,200 for English. This is a difference of four times for largely equivalent information. Whilst it is possible that the extra tokens contribute to the difficulty in reading through the Hindi history, we are unable to separate this from the impact of the script.

Switching languages back and forth is also not of equal difficulty. For example, Qwen achieves 91% accuracy when given a Hinglish memory and an English question in the full context scenario. But when these are reversed (English memory and Hinglish question) accuracy falls to 65%. Indeed, questions in Hinglish proved especially challenging.

### Keyword search breaks across scripts; multilingual search models do not

{% include figure.liquid path="assets/img/2027-04-30-mind-your-language/recall.png" class="img-fluid" %}
<div class="caption">
Keyword search finds the right memory only 46% of the time across languages, unless memories are translated into English first.
</div>

For retrieval, we looked at whether the correct turn was present anywhere in the top five results. BM25 found it in only 46% of cross-lingual cases with original-language storage. Consider the words “bungalow” and “बंगला”: a keyword-based method has very little to work with here. With the English pivot, BM25 recall rose to 93%. BGE-M3 and multilingual E5 were already at around 98% without needing that translation step. Final answer accuracy across S1, S2 and S3 differed by about one percentage point or less. In our experiments, translating the stored memories was much more useful for BM25 than for the multilingual retrievers.

That leaves a small but important set of failures. Around 2–6% of answers are still incorrect, and most of these errors occur after the retriever has successfully found the memory.

### When models fail across languages, they mostly give up

{% include figure.liquid path="assets/img/2027-04-30-mind-your-language/errors.png" class="img-fluid" %}
<div class="caption">
Half of all errors are the model saying “I don’t know” when the answer is in front of it.
</div>

To get a better idea of what was going wrong, we took a [stratified sample of 150 errors](https://anonymous.4open.science/r/cross-lingual-memory-213A/src/analyze_errors.py), labelled them automatically and with an AI assistant, and extrapolated the proportions to the full set of 2,386 errors. We expected to see incorrect dates, names and similar mistakes, but the largest category was false abstention. In other words, the model says it doesn’t know, despite having access to the answer. We estimate that this accounts for 48% of errors overall, 53% in cross-lingual cases and 33% when the languages match. Under full context, the proportion reaches 66%. Distractor answers account for another 19%, and errors involving names, numbers or scripts for 16%.

{% include figure.liquid path="assets/img/2027-04-30-mind-your-language/worked_example.png" class="img-fluid" %}
<div class="caption">
The same model, memory and question: reading the whole history it gives up; reading the 5 retrieved turns it answers correctly.
</div>

Going back to the bungalow question, we can actually see this difference in the two answers. Llama gives up when it reads the whole history. The retriever, however, ranks the correct English turn first out of 40 for the very same Hinglish question. Given the five retrieved turns, Llama answers correctly. Not all mistakes were abstentions, of course. In other examples, Nike became नाइका (Nykaa, the Indian beauty retailer), and UCLA became UC Berkeley.

Perhaps the most striking result was from changing how we asked the question, without necessarily changing its language. An indirect version might read, “The estate agent wants to know when I last came to look at that house with the old kitchen”. With the full history, indirect wording reduced accuracy by 41–49 percentage points. Compared with that, the language gaps we measured were relatively small.

## Limitations

We used Aya to check 330 translations and it approved every one of them. That seemed uncommon so we decided to test it further by adding errors to 48 translations and ran the check again. Aya detected only 2 errors out of them. We decided not to use its results for verifying the translation quality. We ran automated checks and manually read through the translations but we didn’t specify or label any errors in each translation.

This experiment was conducted at a small scale. We tested only two 8B models, one primary judge and just 150 items. Even minor changes in phrasing of question can lead to varied results. These can be reduced by working with a higher number of items in dataset and using multiple models.

## Conclusion

Retrieving relevant memories before giving an answer made a large difference. Initial language gap of around 8 percentage points dropped to less than 2 for Llama. Hinglish questions were hardest to answer when the model read the whole history. BM25 experiment showed how choice of retriever is important when conversation is done in multiple scripts. Another thing that stood out was how frequently the models chose not to answer rather than giving a wrong answer.

For benchmarks like LongMemEval, our results suggest that the language of the memory and the language of the question should be treated as variables of their own. A memory system that looks solid in English can lose several points as soon as the user changes language. Splitting the score into retrieval and reading, as LongMemEval does, is what showed us that the problem sits in reading a long history, not in finding the memory.

If we were to take this study further, we would increase the number of data items and review the translations from multiple native speakers. We would also want to know whether these same patterns hold across a larger set of models.

## Code and Data

All the code, data and results behind this post are available at [this anonymous repository](https://anonymous.4open.science/r/cross-lingual-memory-213A/).
