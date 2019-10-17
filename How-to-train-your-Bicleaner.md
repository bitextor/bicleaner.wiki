# WIP

In this article we'll develop an example to illustrate the recommended way to train Bicleaner from scratch. 
Of course you can follow your own way, but let us unveil our secrets on Bicleaner training 
(trust us, we have done this a zillion times before)

Let's assume you'd like to train a Bicleaner for english-icelandic (en-is)

## What you will need
* A probabilistic dictionary for english->icelandic (is_word en_word prob)
* A probabilistic dictionary for icelandic->english (en_word is_word prob)
* A training corpus (ideally, around 100K of very clean en-is parallel sentences)
* A noisy corpus for english
* A noisy corpus for icelandic

## What you will get
* A english-icelandic classifier
* A character model for english
* A character model for icelandic
* A yaml file with metadata

If you alrady have all the ingredients (training corpus, noisy corpora, dictionaries) beforehand, you won't need to do anything else before running the training command. If not, don't worry:  below we'll show you how to get them all.

# Getting data

## Starting point: a parallel corpus

Good news: You can build everything needed to train Bicleaner from a single parallel corpus.

* If you don't have a corpus large enough to build probabilistic dictionaries (a few million lines), you can download smaller corpus from [Opus](http://opus.nlpl.eu/) and `cat` them to get a larger one. 

* If you have TMXs, you can convert them to plain text by using `tmxt`:

```
python3 tmxt/tmxt.py --codelist en,is smallcorpus.en-is.tmx smallcorpus.en-is.txt
```

* If your corpora happens to be pre-tokenized (it happens sometimes when downloading from Opus), you need to detokenize:

```
cut -f1 smallcorpus.en-is.txt > smallcorpus.en-is.en
cut -f2 smallcorpus.en-is.txt > smallcorpus.en-is.is
moses/tokenizer/detokenizer.perl -l en < smallcorpus.en-is.en > smallcorpus.en-is.detok.en
moses/tokenizer/detokenizer.perl -l is < smallcorpus.en-is.is > smallcorpus.en-is.detok.is
paste smallcorpus.en-is.is  smallcorpus.en-is.detok.is > smallcorpus.en-is
```

* If you do not have enough sentences in your source or target languages, you can try translating from another language by using [Apertium](https://github.com/apertium). For example, if you want to translate a english-swedish corpus for english-icelandic:

```
cut -f1 corpus.en-sv > corpus.en-sv.en
cut -f2 corpus.en-sv > corpus.en-sv.sv
cat corpus.en-sv.sv | awk '{print $0"."}' | apertium swe-isl -u  | awk '{print substr($0, 1, length($0)-1)}'  > corpus.en-is.is
paste corpus.en-sv.en corpus.en-is.is > corpus.en-is
```

## Probabilistic dictionaries

For this, you need a parallel corpus of several million of sentences. First, tokenize and _lowerize_ the  corpus:

```
cat  bigcorpus.en-is| cut -f1 > bigcorpus.en-is.en
cat  bigcorpus.en-is| cut -f2 > bigcorpus.en-is.is

moses/tokenizer/tokenizer.perl -l en < bigcorpus.en-is.en > bigcorpus.en-is.tok.en
moses/tokenizer/tokenizer.perl -l is < bigcorpus.en-is.is > bigcorpus.en-is.tok.is

tr '[:upper:]' '[:lower:]' < bigcorpus.en-is.tok.en > bigcorpus.en-is.tok.low.en
tr '[:upper:]' '[:lower:]' < bigcorpus.en-is.tok.is > bigcorpus.en-is.tok.low.is

mv bigcorpus.en-is.tok.low.en bigcorpus.en-is.clean.en
mv bigcorpus.en-is.tok.low.is bigcorpus.en-is.clean.is
```

And then, build the probabilistic dictionaries:

```
mosesdecoder/scripts/training/train-model.perl --alignment grow-diag-final-and --root-dir /your/working/directory  --corpus bigcorpus.en-is.clean  -f en -e is --mgiza -mgiza-cpus=16 --parallel --first-step 1 --last-step 4 --external-bin-dir /your/path/here/mgiza/mgizapp/bin/
```

Change column orders to match Bicleaner required format:

```
cd model
awk '{print $2" " $1" " $3}' lex.e2f > lex.e2f_2 && mv lex.e2f_2 lex.e2f && awk '{print $2" " $1" " $3}' lex.f2e > lex.f2e_2 && mv lex.f2e_2 lex.f2e
```

Your probabilistic dictionaries should contain this kind of entries:

* lex.e2f: 
Probability of an english word translating into a given icelandic word. In this example, `rediscover` can be translated as `enduruppgötva` or `verðskuldið` with the same probability (`0.5`)
```
...
enduruppgötva rediscover 0.5000000
verðskuldið rediscover 0.5000000
...
```

* lex.f2e:
Probability of an icelandic word translating into a given english word. In this example, `rediscover` can be the translation of `enduruppgötva` with a `0.33` probability, or the translation of `verðskuldið` with a probability of `0.12`.
```
...
rediscover enduruppgötva 0.3333333
rediscover verðskuldið 0.1250000
...
```

At this point, you just need to gzip your dictionaries:

```
gzip lex.e2f -c > dict-en.gz
gzip lex.f2e -c > dict-is.gz
```
and you'll have the required two probabilistic dictionaries fully compatible with Bicleaner, but we recommend to prune them to remove very uncommon dictionary entries (for example, those whose probability is less than 10  times lower than the maximum one).

(TODO: link to "bicleaner-merge-dictionaries.py" snippet. Or release as an util, or in my github. But even if we don't use the merging thing, is quite useful for pruning. )

```
calc_freqs() {
tr " " "\n" <$1 | grep -v "^$" | LC_ALL=POSIX sort |uniq -c |LC_ALL=POSIX sort -nr >$1.freq
}
export -f calc_freqs
parallel --no-notice calc_freqs ::: $(find . -type f -name "*.clean.??")

python3.7 bicleaner-merge-dictionaries.py inputfile.en dict-en.gz -s 100 --stopwords swords.en -n 10 -g -f 1
python3.7 bicleaner-merge-dictionaries.py inputfile.is dict-is.gz -s 100 --stopwords swords.is -n 10 -g -f 1
```

## Training corpus
If you have a super clean parallel corpus, containing around 100K parallel sentences, you can skip this part. 
If not, you can build a cleaner corpus from a not-so-clean parallel corpus by using Bifixer and the Bicleaner Hardrules.

First, apply Bifixer:
```
python3.7 bifixer/bifixer/bifixer.py --scol 1 --tcol 2 --ignore_duplicates corpus.en-is corpus.en-is.bifixed en is
```
Then, apply the hardrules:

```
python3.7 bicleaner/bicleaner/bicleaner_hardrules.py corpus.en-is.bifixed corpus.en-is.annotated -s en -t is --scol 1 --tcol 2 --annotated_output
```

If any of your source or target languages is easily mistaked with other similar languages (for example, norwegian and danish, galician and portuguese...), you may need to use the `--disable_lang_ident` when running Hardrules. You can detect if this is happening by running:

```
cat corpus.en-is.annotated | awk -F'\t' '{print $4}' | sort | uniq -c | sort -nr
```

If language-related annotations are high (`c_different_language`,  `c_reliable_long_language(right, targetlang)`and/or `c_reliable_long_language(left, sourcelang)`): you are probably experiencing this issue (so you _really want_ to use the `--disable_lang_ident` flag)

Once you have an annotated version of your corpus, you can get the cleaner parallel sentences and use these as a training corpus (100K is a good number):

```
cat corpus.en-is.annotated  | grep "keep$" |  shuf -n 100000 | cut -f1,2 > train.en-is
```

## Noisy corpora

If you have examples of noisy (monolingual) corpora for source and target, you can skip this part.
If not, we noticed that building synthetic noise from the training corpus will provide quite good results when used to build the character language model.

```
cat train.en-is | cut -f1 | python3.6 shuffle.py - > noisy.en-is.en
cat train.en-is | cut -f2 | python3.6 shuffle.py - > noisy.en-is.is
```

With `shuffle.py` being as naive as: 

```
import random
import sys

for i in sys.stdin:
   s = i.strip()
   print(''.join(random.sample(s,len(s))))
```

# Train Bicleaner:

The most commonly used command (and the one you probably want to use) is the following:

```
python3.7 bicleaner/bicleaner_train.py 
trainingcorpus.en-is 
--treat_oovs --normalize_by_length
-s en -t is
-d dict-en.gz -D dict-is.gz
-b 1000 -c en-is.classifier
-g 50000 -w 50000 
-m en-is.yaml
--classifier_type random_forest
--noisy_examples_file_sl noisy.en-is.en --noisy_examples_file_tl noisy.en-is.is
--lm_training_file_sl lmtrain.en-is.en --lm_training_file_tl lmtrain.en-is.is
--lm_file_sl model.en-is.en  --lm_file_tl model.en-is.is
```
Remember to check in the Readme (TODO: link here) all the available options and choose those that are the most useful for you.

**Tip**: As for the Hardrules, if your languages are easily confused with other languages, you'll want to use the `--disable_lang_ident`  
(TODO: And we probably want to implement that flag as well xD)

**Tip**: If you plan to distribute your 'language pack', you'll want to modify `en-is.yaml` to use  relative paths instead of absolute.

#  Bicleaning a corpus:
At this point, you probably want to try your freshly trained Bicleaner on a real corpus. Just run:

```
python3.7 bicleaner/bicleaner/bicleaner_classifier_full.py testcorpus.en-is testcorpus.en-is.classified en-is.yaml --scol 1 --tcol 2
```

TODO: Add something here about scores and hardrules

# Software

## Bicleaner
TODO: Write something here
```
TODO: How to install Bicleaner here
```

## Mgiza 
TODO: required for blablabla
```
git clone https://github.com/moses-smt/mgiza.git
cd mgiza/mgizapp
cmake .
make
make install
export PATH=$PATH:/your/path/here/mgiza/mgizapp/bin
```

## Moses
TODO: required for blablabla
```
git clone https://github.com/moses-smt/mosesdecoder.git
cd mosesdecoder
./bjam -j32
cp /your/path/here/mgiza/experimental/alignment-enabled/MGIZA/scripts/merge_alignment.py /your/path/here/mgiza/mgizapp/bin/
```

## KenLM 
TODO: required for blablabla
```
git clone https://github.com/kpu/kenlm
cd kenlm
python3.6 -m pip install . --install-option="--max_order 7"
cd build
cmake .. -DKENLM_MAX_ORDER=7 -DCMAKE_INSTALL_PREFIX:PATH=/your/python/env/path/here/
make -j all install
```

## tmxt
TODO: Useful for this and that.
```
git clone http://github.com/sortiz/tmxt
```
TODO: explain tmxplore and tmxt

## Apertium
TODO: Useful for this and that.
```
TODO:Apertium installation here
TODO:Apertium language packs installation here
```

## Bifixer
TODO: Useful for this and that
```
TODO: Bifixer installation here
```
 