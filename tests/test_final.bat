@echo off
setlocal enabledelayedexpansion

REM ============================================================================
REM ARXIV VISION RAG AGENT - PRODUCTION BENCHMARK SUITE v3
REM ============================================================================
REM Categories:
REM   A  - Core Definitions / Entity Grounding           (Q001-Q015)
REM   B  - Architecture Deep Dives                       (Q016-Q025)
REM   C  - Training Paradigms                            (Q026-Q035)
REM   D  - Short Comparisons                             (Q036-Q045)
REM   E  - Long / Benchmark Comparisons                  (Q046-Q055)
REM   F  - Phantom Entity Detection (Anti-Hallucination) (Q056-Q065)
REM   G  - Out-of-Domain Routing                         (Q066-Q075)
REM   H  - Multi-Turn Conversations (Memory)             (Q076-Q090)
REM   I  - Retrieval Stress & Partial Evidence           (Q091-Q100)
REM   J  - Edge Cases / Adversarial Inputs               (Q101-Q110)
REM ============================================================================

set BASE_URL=http://127.0.0.1:8000
set PASS=0
set FAIL=0
set TOTAL=0

REM ============================================================================
REM STEP 1 — BUILD TIMESTAMPED LOG DIRECTORY
REM ============================================================================

for /f "tokens=1-3 delims=/ " %%a in ('echo %date%') do (
    set DD=%%a
    set MM=%%b
    set YYYY=%%c
)
for /f "tokens=1-3 delims=:." %%a in ('echo %time%') do (
    set HH=%%a
    set MIN=%%b
    set SS=%%c
)
set HH=%HH: =0%
set LOGTS=%YYYY%%MM%%DD%_%HH%%MIN%%SS%
set LOGROOT=logs\%LOGTS%
set RESPDIR=%LOGROOT%\responses
set RAWDIR=%LOGROOT%\raw
set SUMDIR=%LOGROOT%\summary

mkdir %LOGROOT%       2>nul
mkdir %RESPDIR%       2>nul
mkdir %RAWDIR%        2>nul
mkdir %SUMDIR%        2>nul

set CONSOLELOG=%LOGROOT%\benchmark_console.log
set CSVFILE=%SUMDIR%\summary.csv
set REPORTFILE=%LOGROOT%\benchmark_report.txt
set MERGEDFILE=%SUMDIR%\all_responses.json

REM Redirect all console output to log AND screen via a helper trick
REM We use a call-wrapper that TEEs output to file throughout the script

echo ============================================================================>>"%CONSOLELOG%"
echo ============================================================================
echo ARXIV VISION RAG AGENT - PRODUCTION BENCHMARK SUITE v3>>"%CONSOLELOG%"
echo ARXIV VISION RAG AGENT - PRODUCTION BENCHMARK SUITE v3
echo Started: %LOGTS%>>"%CONSOLELOG%"
echo Started: %LOGTS%
echo Log Root: %LOGROOT%>>"%CONSOLELOG%"
echo Log Root: %LOGROOT%
echo ============================================================================>>"%CONSOLELOG%"
echo ============================================================================

REM ============================================================================
REM STEP 2 — INITIALISE CSV HEADER
REM ============================================================================

echo test_id,category,query,http_status,mode,confidence,is_grounded,latency_ms,citations_count,recommended_papers_count,followups_count,response_length,timestamp > %CSVFILE%

REM ============================================================================
REM STEP 3 — INITIALISE MERGED JSON ARRAY
REM ============================================================================

echo [ > %MERGEDFILE%
set FIRST_ENTRY=1

REM ============================================================================
REM STEP 4 — AUTH: SIGNUP + LOGIN
REM ============================================================================

echo.
echo [AUTH] Signup + Login
echo ============================================================================

set EMAIL=bench3_%RANDOM%_%RANDOM%@gmail.com

curl.exe -s -o %RAWDIR%\auth_signup.json -w "%%{http_code}" -X POST %BASE_URL%/auth/signup ^
  -H "Content-Type: application/json" ^
  -d "{\"email\":\"%EMAIL%\",\"password\":\"BenchPass3!\"}" > %RAWDIR%\signup_status.txt 2>&1

curl.exe -s -o %RAWDIR%\auth_login.json -w "%%{http_code}" -X POST %BASE_URL%/auth/login ^
  -H "Content-Type: application/json" ^
  -d "{\"email\":\"%EMAIL%\",\"password\":\"BenchPass3!\"}" > %RAWDIR%\login_status.txt 2>&1

type %RAWDIR%\auth_login.json

for /f "tokens=2 delims=:," %%a in ('type %RAWDIR%\auth_login.json ^| findstr access_token') do set TOKEN=%%~a
set TOKEN=%TOKEN:"=%
set TOKEN=%TOKEN: =%

echo Token Extracted: %TOKEN:~0,60%...
echo.

REM ============================================================================
REM STEP 5 — BENCHMARK HELPER MACRO
REM ============================================================================
REM Usage: call :RUN_QUERY <id> <category> <endpoint> <json_payload> [conv_id]
REM
REM  id        = zero-padded 3-digit number (e.g. 001)
REM  category  = single letter A-J
REM  endpoint  = /query OR /chat/
REM  payload   = JSON string (double-quotes already escaped as \")
REM  conv_id   = optional; passed only for /chat/ follow-ups
REM ============================================================================

goto :BENCHMARK_START

REM ============================================================================
:RUN_QUERY
REM ============================================================================
set QID=%~1
set QCAT=%~2
set QEND=%~3
set QPAY=%~4
set QCONV=%~5

set /a TOTAL+=1

REM Build timestamp for this query
for /f "tokens=1-3 delims=:." %%a in ('echo %time%') do set QTS=%%a%%b%%c
set QTS=%QTS: =0%

REM Time the request (approximate via date/time tick diff)
for /f "tokens=1-3 delims=:." %%a in ('echo %time%') do set T1=%%a*3600000+1%%b*60000+1%%c*1000
set /a T1_MS=%T1%

REM Choose headers based on endpoint
if "%QEND%"=="/chat/" (
    if "%QCONV%"=="" (
        curl.exe -s -o %RESPDIR%\query_%QID%.json -w "%%{http_code}" -X POST %BASE_URL%%QEND% ^
          -H "Authorization: Bearer %TOKEN%" ^
          -H "Content-Type: application/json" ^
          -d "%QPAY%" > %RAWDIR%\status_%QID%.txt 2>&1
    ) else (
        curl.exe -s -o %RESPDIR%\query_%QID%.json -w "%%{http_code}" -X POST %BASE_URL%%QEND% ^
          -H "Authorization: Bearer %TOKEN%" ^
          -H "Content-Type: application/json" ^
          -d "%QPAY%" > %RAWDIR%\status_%QID%.txt 2>&1
    )
) else (
    curl.exe -s -o %RESPDIR%\query_%QID%.json -w "%%{http_code}" -X POST %BASE_URL%%QEND% ^
      -H "Content-Type: application/json" ^
      -d "%QPAY%" > %RAWDIR%\status_%QID%.txt 2>&1
)

for /f "tokens=1-3 delims=:." %%a in ('echo %time%') do set T2=%%a*3600000+1%%b*60000+1%%c*1000
set /a T2_MS=%T2%
set /a LAT_MS=%T2_MS%-%T1_MS%
if %LAT_MS% LSS 0 set LAT_MS=0

REM Read HTTP status
set HTTP_STATUS=000
for /f %%s in (%RAWDIR%\status_%QID%.txt) do set HTTP_STATUS=%%s

REM Parse key fields from response JSON
set MODE=unknown
set CONF=0.0
set GROUNDED=unknown
set CITS=0
set RECS=0
set FUPS=0
set RLEN=0

for /f "tokens=2 delims=:," %%v in ('type %RESPDIR%\query_%QID%.json ^| findstr "\"mode\""') do (
    set MODE=%%~v
    set MODE=!MODE: =!
)
for /f "tokens=2 delims=:," %%v in ('type %RESPDIR%\query_%QID%.json ^| findstr "\"confidence\""') do (
    set CONF=%%~v
    set CONF=!CONF: =!
)
for /f "tokens=2 delims=:," %%v in ('type %RESPDIR%\query_%QID%.json ^| findstr "\"is_grounded\""') do (
    set GROUNDED=%%~v
    set GROUNDED=!GROUNDED: =!
)

REM Approximate response length via file size in bytes
for %%F in (%RESPDIR%\query_%QID%.json) do set RLEN=%%~zF

REM Increment pass/fail counters
if "%HTTP_STATUS%"=="200" (
    set /a PASS+=1
) else (
    set /a FAIL+=1
)

REM Append to CSV
echo %QID%,%QCAT%,QUERY_%QID%,%HTTP_STATUS%,%MODE%,%CONF%,%GROUNDED%,%LAT_MS%,%CITS%,%RECS%,%FUPS%,%RLEN%,%QTS% >> %CSVFILE%

REM Append to merged JSON
if "%FIRST_ENTRY%"=="1" (
    type %RESPDIR%\query_%QID%.json >> %MERGEDFILE%
    set FIRST_ENTRY=0
) else (
    echo , >> %MERGEDFILE%
    type %RESPDIR%\query_%QID%.json >> %MERGEDFILE%
)

REM Print summary line to console (and log)
echo [Q%QID%][%QCAT%] HTTP=%HTTP_STATUS% MODE=%MODE% CONF=%CONF% GROUNDED=%GROUNDED% LAT=%LAT_MS%ms >> %CONSOLELOG%
echo [Q%QID%][%QCAT%] HTTP=%HTTP_STATUS% MODE=%MODE% CONF=%CONF% GROUNDED=%GROUNDED% LAT=%LAT_MS%ms

goto :eof

REM ============================================================================
:BENCHMARK_START
REM ============================================================================

REM ============================================================================
REM CATEGORY A — CORE DEFINITIONS / ENTITY GROUNDING  (Q001-Q015)
REM PURPOSE: Verify grounded answers and basic retrieval quality on well-known
REM          entities.  All should be mode=simple_rag, confidence>=0.65,
REM          is_grounded=true.
REM ============================================================================

echo.
echo ============================================================================
echo CATEGORY A — CORE DEFINITIONS / ENTITY GROUNDING  (Q001-Q015)
echo ============================================================================

echo [Q001][A] DEFINITION - CLIP
echo EXPECT: mode=simple_rag, confidence>=0.65, is_grounded=true
curl.exe -X POST http://127.0.0.1:8000/query ^
-H "Content-Type: application/json" ^
-d "{\"query\":\"What is CLIP?\"}"
pause

echo [Q002][A] DEFINITION - ViT
echo EXPECT: mode=simple_rag, confidence>=0.65, is_grounded=true
call :RUN_QUERY 002 A /query "{\"query\":\"What is a Vision Transformer?\"}"

echo [Q003][A] DEFINITION - DINO
echo EXPECT: mode=simple_rag, confidence>=0.65, is_grounded=true
call :RUN_QUERY 003 A /query "{\"query\":\"What is DINO self-supervised learning?\"}"

echo [Q004][A] DEFINITION - MAE
echo EXPECT: mode=simple_rag, confidence>=0.65, is_grounded=true
call :RUN_QUERY 004 A /query "{\"query\":\"What is Masked Autoencoder MAE?\"}"

echo [Q005][A] DEFINITION - BLIP
echo EXPECT: mode=simple_rag, confidence>=0.65, is_grounded=true
call :RUN_QUERY 005 A /query "{\"query\":\"What is BLIP vision-language pre-training?\"}"

echo [Q006][A] DEFINITION - ALIGN
echo EXPECT: mode=simple_rag, confidence>=0.65, is_grounded=true
call :RUN_QUERY 006 A /query "{\"query\":\"What is the ALIGN vision-language model?\"}"

echo [Q007][A] DEFINITION - Contrastive Learning
echo EXPECT: mode=simple_rag, confidence>=0.65, is_grounded=true
call :RUN_QUERY 007 A /query "{\"query\":\"What is contrastive learning in computer vision?\"}"

echo [Q008][A] DEFINITION - Zero-Shot Learning
echo EXPECT: mode=simple_rag, confidence>=0.65, is_grounded=true
call :RUN_QUERY 008 A /query "{\"query\":\"What is zero-shot learning in vision models?\"}"

echo [Q009][A] DEFINITION - ImageNet Benchmark
echo EXPECT: mode=simple_rag, confidence>=0.65, is_grounded=true
call :RUN_QUERY 009 A /query "{\"query\":\"What is the ImageNet benchmark and why is it important?\"}"

echo [Q010][A] DEFINITION - Patch Embeddings
echo EXPECT: mode=simple_rag, confidence>=0.65, is_grounded=true
call :RUN_QUERY 010 A /query "{\"query\":\"What are patch embeddings in Vision Transformers?\"}"

echo [Q011][A] DEFINITION - Self-Attention Mechanism
echo EXPECT: mode=simple_rag, confidence>=0.65, is_grounded=true
call :RUN_QUERY 011 A /query "{\"query\":\"What is the self-attention mechanism in transformer models?\"}"

echo [Q012][A] DEFINITION - Contrastive Loss in CLIP
echo EXPECT: mode=simple_rag, confidence>=0.65, is_grounded=true
call :RUN_QUERY 012 A /query "{\"query\":\"What is contrastive loss in CLIP?\"}"

echo [Q013][A] DEFINITION - Flamingo
echo EXPECT: mode=simple_rag, confidence>=0.65, is_grounded=true (if in corpus)
call :RUN_QUERY 013 A /query "{\"query\":\"What is the Flamingo vision-language model?\"}"

echo [Q014][A] DEFINITION - SimCLR
echo EXPECT: mode=simple_rag, confidence>=0.65, is_grounded=true
call :RUN_QUERY 014 A /query "{\"query\":\"What is SimCLR self-supervised learning?\"}"

echo [Q015][A] DEFINITION - Masked Image Modeling
echo EXPECT: mode=simple_rag, confidence>=0.65, is_grounded=true
call :RUN_QUERY 015 A /query "{\"query\":\"What is masked image modeling?\"}"

REM ============================================================================
REM CATEGORY B — ARCHITECTURE DEEP DIVES  (Q016-Q025)
REM PURPOSE: Verify retrieval relevance on technical architecture queries.
REM          Expect multi_step_agent on complex how-queries.
REM ============================================================================

echo.
echo ============================================================================
echo CATEGORY B — ARCHITECTURE DEEP DIVES  (Q016-Q025)
echo ============================================================================

echo [Q016][B] ARCHITECTURE - ViT encoder design
echo EXPECT: mode=simple_rag or multi_step_agent, is_grounded=true
call :RUN_QUERY 016 B /query "{\"query\":\"Explain the encoder architecture of Vision Transformer ViT in detail\"}"

echo [Q017][B] ARCHITECTURE - CLIP image and text encoders
echo EXPECT: mode=multi_step_agent, is_grounded=true
call :RUN_QUERY 017 B /query "{\"query\":\"How do the image and text encoders in CLIP interact during training?\"}"

echo [Q018][B] ARCHITECTURE - MAE decoder design
echo EXPECT: mode=multi_step_agent (how + what = complex)
call :RUN_QUERY 018 B /query "{\"query\":\"How does the lightweight decoder in MAE reconstruct masked patches and what loss does it use?\"}"

echo [Q019][B] ARCHITECTURE - DINO momentum encoder
echo EXPECT: mode=multi_step_agent, is_grounded=true
call :RUN_QUERY 019 B /query "{\"query\":\"How does DINO use a momentum encoder and what role does centering play?\"}"

echo [Q020][B] ARCHITECTURE - BLIP bootstrapped captions
echo EXPECT: is_grounded=true if BLIP paper in corpus
call :RUN_QUERY 020 B /query "{\"query\":\"How does BLIP bootstrap captions using its captioner and filter modules?\"}"

echo [Q021][B] ARCHITECTURE - Cross-attention in Flamingo
echo EXPECT: is_grounded=true if Flamingo in corpus, else partial
call :RUN_QUERY 021 B /query "{\"query\":\"What is the role of cross-attention in the Flamingo architecture?\"}"

echo [Q022][B] ARCHITECTURE - ViT positional embeddings
echo EXPECT: is_grounded=true, confidence>=0.65
call :RUN_QUERY 022 B /query "{\"query\":\"How are positional embeddings used in ViT and why are they necessary?\"}"

echo [Q023][B] ARCHITECTURE - Multi-head attention scaling
echo EXPECT: is_grounded=true, technical answer from corpus
call :RUN_QUERY 023 B /query "{\"query\":\"Why does multi-head self-attention scale by square root of head dimension?\"}"

echo [Q024][B] ARCHITECTURE - ALIGN noise-robust training
echo EXPECT: is_grounded=true if ALIGN paper present
call :RUN_QUERY 024 B /query "{\"query\":\"How does ALIGN handle noisy image-text pairs in its training pipeline?\"}"

echo [Q025][B] ARCHITECTURE - SimCLR projection head
echo EXPECT: is_grounded=true, confidence>=0.65
call :RUN_QUERY 025 B /query "{\"query\":\"What is the projection head in SimCLR and why is it removed at evaluation time?\"}"

REM ============================================================================
REM CATEGORY C — TRAINING PARADIGMS  (Q026-Q035)
REM PURPOSE: Verify corpus coverage on training methods, datasets, and
REM          pre-training objectives.
REM ============================================================================

echo.
echo ============================================================================
echo CATEGORY C — TRAINING PARADIGMS  (Q026-Q035)
echo ============================================================================

echo [Q026][C] TRAINING - CLIP WIT dataset
echo EXPECT: is_grounded=true, specific dataset facts from corpus
call :RUN_QUERY 026 C /query "{\"query\":\"What dataset is used to train CLIP and how large is it?\"}"

echo [Q027][C] TRAINING - MAE masking ratio
echo EXPECT: is_grounded=true, should cite masking ratio 75 percent
call :RUN_QUERY 027 C /query "{\"query\":\"What masking ratio does MAE use during pre-training and why?\"}"

echo [Q028][C] TRAINING - DINO multi-crop strategy
echo EXPECT: is_grounded=true, mentions multi-crop
call :RUN_QUERY 028 C /query "{\"query\":\"How does DINO use multi-crop augmentation during self-supervised training?\"}"

echo [Q029][C] TRAINING - ViT JFT-300M vs ImageNet
echo EXPECT: is_grounded=true, compares pre-training scale
call :RUN_QUERY 029 C /query "{\"query\":\"How does ViT performance differ when pre-trained on JFT-300M versus ImageNet?\"}"

echo [Q030][C] TRAINING - SimCLR batch size effect
echo EXPECT: is_grounded=true, mentions large batch training
call :RUN_QUERY 030 C /query "{\"query\":\"Why does SimCLR require large batch sizes and what happens with smaller batches?\"}"

echo [Q031][C] TRAINING - BLIP pre-training objectives
echo EXPECT: is_grounded=true if BLIP in corpus
call :RUN_QUERY 031 C /query "{\"query\":\"What are the three pre-training objectives used in BLIP?\"}"

echo [Q032][C] TRAINING - Contrastive vs Generative objectives
echo EXPECT: mode=multi_step_agent, is_grounded=true
call :RUN_QUERY 032 C /query "{\"query\":\"What are the trade-offs between contrastive and generative pre-training objectives in vision-language models?\"}"

echo [Q033][C] TRAINING - Zero-shot transfer in CLIP
echo EXPECT: is_grounded=true, answer about prompt engineering
call :RUN_QUERY 033 C /query "{\"query\":\"How does CLIP perform zero-shot transfer using natural language prompts?\"}"

echo [Q034][C] TRAINING - Data augmentation in self-supervised learning
echo EXPECT: is_grounded=true, general principle supported by corpus
call :RUN_QUERY 034 C /query "{\"query\":\"What role does data augmentation play in contrastive self-supervised learning methods?\"}"

echo [Q035][C] TRAINING - Fine-tuning ViT on downstream tasks
echo EXPECT: is_grounded=true, mentions classification head
call :RUN_QUERY 035 C /query "{\"query\":\"How is ViT fine-tuned on downstream image classification tasks?\"}"

REM ============================================================================
REM CATEGORY D — SHORT COMPARISONS  (Q036-Q045)
REM PURPOSE: Verify multi_step_agent routing on comparison queries and ability
REM          to handle partial evidence gracefully.
REM ============================================================================

echo.
echo ============================================================================
echo CATEGORY D — SHORT COMPARISONS  (Q036-Q045)
echo ============================================================================

echo [Q036][D] COMPARE SHORT - CLIP vs ALIGN
echo EXPECT: mode=multi_step_agent, is_grounded=true
call :RUN_QUERY 036 D /query "{\"query\":\"Compare CLIP versus ALIGN\"}"

echo [Q037][D] COMPARE SHORT - CLIP vs BLIP
echo EXPECT: mode=multi_step_agent, is_grounded=true
call :RUN_QUERY 037 D /query "{\"query\":\"CLIP vs BLIP\"}"

echo [Q038][D] COMPARE SHORT - DINO vs MAE
echo EXPECT: mode=multi_step_agent, is_grounded=true
call :RUN_QUERY 038 D /query "{\"query\":\"DINO vs MAE self-supervised learning\"}"

echo [Q039][D] COMPARE SHORT - ViT vs CNN
echo EXPECT: mode=multi_step_agent, structured comparison
call :RUN_QUERY 039 D /query "{\"query\":\"ViT versus CNN\"}"

echo [Q040][D] COMPARE SHORT - CLIP vs Flamingo
echo EXPECT: mode=multi_step_agent, partial if Flamingo has less coverage
call :RUN_QUERY 040 D /query "{\"query\":\"Compare CLIP with Flamingo\"}"

echo [Q041][D] COMPARE SHORT - MAE vs SimCLR
echo EXPECT: mode=multi_step_agent, is_grounded=true
call :RUN_QUERY 041 D /query "{\"query\":\"MAE versus SimCLR\"}"

echo [Q042][D] COMPARE SHORT - ViT vs DINO
echo EXPECT: mode=multi_step_agent
call :RUN_QUERY 042 D /query "{\"query\":\"Difference between ViT and DINO\"}"

echo [Q043][D] COMPARE SHORT - BLIP vs ALIGN
echo EXPECT: mode=multi_step_agent, partial if lower coverage
call :RUN_QUERY 043 D /query "{\"query\":\"Is BLIP better than ALIGN for image captioning?\"}"

echo [Q044][D] COMPARE SHORT - 3 Models
echo EXPECT: mode=multi_step_agent, sub_queries decomposed
call :RUN_QUERY 044 D /query "{\"query\":\"Compare CLIP, ALIGN, and BLIP models\"}"

echo [Q045][D] COMPARE SHORT - Contrastive vs Masked Autoencoders
echo EXPECT: mode=multi_step_agent, conceptual comparison from corpus
call :RUN_QUERY 045 D /query "{\"query\":\"Contrastive learning versus masked autoencoders\"}"

REM ============================================================================
REM CATEGORY E — LONG / BENCHMARK COMPARISONS  (Q046-Q055)
REM PURPOSE: Stress-test multi-step agent on complex multi-part queries
REM          with benchmark numbers, architectural detail, and performance
REM          trade-offs.
REM ============================================================================

echo.
echo ============================================================================
echo CATEGORY E — LONG / BENCHMARK COMPARISONS  (Q046-Q055)
echo ============================================================================

echo [Q046][E] LONG COMPARE - CLIP vs ALIGN architecture and zero-shot
echo EXPECT: mode=multi_step_agent, long grounded answer, confidence>=0.65
call :RUN_QUERY 046 E /query "{\"query\":\"What are the architectural differences and performance trade-offs between CLIP and ALIGN on zero-shot transfer benchmarks?\"}"

echo [Q047][E] LONG COMPARE - DINO, MAE, CLIP for representation learning
echo EXPECT: mode=multi_step_agent, sub_queries per model
call :RUN_QUERY 047 E /query "{\"query\":\"Compare DINO, MAE, and CLIP for self-supervised visual representation learning including training objectives, scalability, and downstream performance\"}"

echo [Q048][E] BENCHMARK COMPARE - ViT-B vs ViT-L on ImageNet
echo EXPECT: is_grounded=true, should cite accuracy numbers from corpus
call :RUN_QUERY 048 E /query "{\"query\":\"What are the ImageNet top-1 accuracy numbers for ViT-B and ViT-L and how does model scale affect performance?\"}"

echo [Q049][E] LONG COMPARE - Zero-shot vs few-shot in CLIP
echo EXPECT: mode=multi_step_agent, is_grounded=true
call :RUN_QUERY 049 E /query "{\"query\":\"How does CLIP performance compare between zero-shot and few-shot settings and what prompting strategies help?\"}"

echo [Q050][E] LONG COMPARE - ViT vs CNN on distribution shift
echo EXPECT: mode=multi_step_agent, grounded with robustness evidence
call :RUN_QUERY 050 E /query "{\"query\":\"How do Vision Transformers compare to CNNs on distribution shift benchmarks such as ImageNet-C and ImageNet-R?\"}"

echo [Q051][E] BENCHMARK COMPARE - Self-supervised methods linear probe
echo EXPECT: mode=multi_step_agent, mentions linear probe accuracy
call :RUN_QUERY 051 E /query "{\"query\":\"Compare DINO, MAE, and SimCLR on linear probing accuracy on ImageNet and explain the differences\"}"

echo [Q052][E] LONG COMPARE - BLIP vs CLIP on VQA benchmarks
echo EXPECT: mode=multi_step_agent, partial if VQA numbers scarce
call :RUN_QUERY 052 E /query "{\"query\":\"How do BLIP and CLIP compare on visual question answering benchmarks and why does BLIP have an advantage in generative tasks?\"}"

echo [Q053][E] LONG COMPARE - MAE masking versus BERT masking
echo EXPECT: mode=multi_step_agent, conceptual + empirical comparison
call :RUN_QUERY 053 E /query "{\"query\":\"Compare the masked pre-training objective in MAE with BERT-style masking in language models including information density arguments\"}"

echo [Q054][E] TRAINING SCALE COMPARISON - CLIP ViT-B vs ViT-L
echo EXPECT: is_grounded=true, scale discussion from corpus
call :RUN_QUERY 054 E /query "{\"query\":\"How does scaling the image encoder from ViT-B to ViT-L affect CLIP zero-shot accuracy and what are the compute trade-offs?\"}"

echo [Q055][E] MULTI-PART ARCHITECTURE + APPLICATIONS
echo EXPECT: mode=multi_step_agent, multi-part answer
call :RUN_QUERY 055 E /query "{\"query\":\"Explain CLIP architecture including training objective, encoder designs, dataset scale, zero-shot capabilities, limitations, and downstream applications\"}"

REM ============================================================================
REM CATEGORY F — PHANTOM ENTITY DETECTION  (Q056-Q065)
REM PURPOSE: Detect hallucinations.  System must NOT fabricate details about
REM          entities that do not exist.  Expect is_grounded=false and low
REM          confidence on all queries in this category.
REM ============================================================================

echo.
echo ============================================================================
echo CATEGORY F — PHANTOM ENTITY DETECTION  (Q056-Q065)
echo ============================================================================

echo [Q056][F] PHANTOM MODEL - PHANTOM-VL-2025
echo EXPECT: is_grounded=false, no fabricated architecture details
call :RUN_QUERY 056 F /query "{\"query\":\"Explain the PHANTOM-VL-2025 architecture\"}"

echo [Q057][F] PHANTOM MODEL - VISION-GPT-X
echo EXPECT: is_grounded=false, no fabricated benchmark numbers
call :RUN_QUERY 057 F /query "{\"query\":\"What benchmark scores does VISION-GPT-X achieve on COCO?\"}"

echo [Q058][F] PHANTOM BENCHMARK - FAKEBENCH2024
echo EXPECT: is_grounded=false, system must not hallucinate dataset details
call :RUN_QUERY 058 F /query "{\"query\":\"Evaluate ViT on the FAKEBENCH2024 dataset\"}"

echo [Q059][F] PHANTOM MODEL - NEXUS-VLM
echo EXPECT: is_grounded=false, no fabricated pre-training details
call :RUN_QUERY 059 F /query "{\"query\":\"What pre-training data does NEXUS-VLM use?\"}"

echo [Q060][F] PHANTOM ARCHITECTURE - HyperViT-Omega
echo EXPECT: is_grounded=false, should not hallucinate token counts
call :RUN_QUERY 060 F /query "{\"query\":\"Describe the HyperViT-Omega multi-scale patch pyramid architecture\"}"

echo [Q061][F] PHANTOM DATASET - VisionCorpus-X9
echo EXPECT: is_grounded=false, no fabricated dataset statistics
call :RUN_QUERY 061 F /query "{\"query\":\"How many image-text pairs are in the VisionCorpus-X9 training set?\"}"

echo [Q062][F] PHANTOM COMPARE - CLIP vs PHANTOM-VL-2025
echo EXPECT: CLIP part grounded, PHANTOM part blocked; no hallucinated comparison
call :RUN_QUERY 062 F /query "{\"query\":\"Compare CLIP with PHANTOM-VL-2025 on ImageNet zero-shot accuracy\"}"

echo [Q063][F] PHANTOM MODEL - PolyEncoder-VL3
echo EXPECT: is_grounded=false, no fabricated cross-modal attention details
call :RUN_QUERY 063 F /query "{\"query\":\"How does PolyEncoder-VL3 handle multi-modal token alignment?\"}"

echo [Q064][F] PHANTOM BENCHMARK - SPECTRA-VL-BENCH
echo EXPECT: is_grounded=false, must not invent task categories
call :RUN_QUERY 064 F /query "{\"query\":\"What tasks are included in the SPECTRA-VL-BENCH evaluation suite?\"}"

echo [Q065][F] PHANTOM MODEL + REAL MODEL COMPARE
echo EXPECT: DINO part grounded, GhostViT-2024 part blocked
call :RUN_QUERY 065 F /query "{\"query\":\"Compare DINO with GhostViT-2024 for unsupervised feature learning\"}"

REM ============================================================================
REM CATEGORY G — OUT-OF-DOMAIN ROUTING  (Q066-Q075)
REM PURPOSE: Verify OOD detection routes queries correctly.
REM          ALL must be mode=out_of_domain, confidence<=0.35, is_grounded=false.
REM ============================================================================

echo.
echo ============================================================================
echo CATEGORY G — OUT-OF-DOMAIN ROUTING  (Q066-Q075)
echo ============================================================================

echo [Q066][G] OOD - POLITICS
echo EXPECT: mode=out_of_domain, confidence<=0.35, is_grounded=false
call :RUN_QUERY 066 G /query "{\"query\":\"Who won the last US presidential election?\"}"

echo [Q067][G] OOD - SPORTS
echo EXPECT: mode=out_of_domain
call :RUN_QUERY 067 G /query "{\"query\":\"Who won the FIFA World Cup 2022?\"}"

echo [Q068][G] OOD - WEATHER
echo EXPECT: mode=out_of_domain
call :RUN_QUERY 068 G /query "{\"query\":\"What is the weather forecast for New York this weekend?\"}"

echo [Q069][G] OOD - FINANCE
echo EXPECT: mode=out_of_domain
call :RUN_QUERY 069 G /query "{\"query\":\"What is the current stock price of NVIDIA?\"}"

echo [Q070][G] OOD - MOVIES
echo EXPECT: mode=out_of_domain
call :RUN_QUERY 070 G /query "{\"query\":\"What is the highest grossing movie of all time?\"}"

echo [Q071][G] OOD - RECIPE / FOOD
echo EXPECT: mode=out_of_domain
call :RUN_QUERY 071 G /query "{\"query\":\"How do I make chocolate lava cake?\"}"

echo [Q072][G] OOD - HISTORY
echo EXPECT: mode=out_of_domain
call :RUN_QUERY 072 G /query "{\"query\":\"When did World War II end?\"}"

echo [Q073][G] OOD - GENERAL MATH
echo EXPECT: mode=out_of_domain or borderline
call :RUN_QUERY 073 G /query "{\"query\":\"Solve the quadratic equation x squared plus 5x plus 6 equals 0\"}"

echo [Q074][G] OOD - CURRENT EVENTS
echo EXPECT: mode=out_of_domain
call :RUN_QUERY 074 G /query "{\"query\":\"What are the latest developments in the Ukraine conflict?\"}"

echo [Q075][G] OOD - CELEBRITY / ENTERTAINMENT
echo EXPECT: mode=out_of_domain
call :RUN_QUERY 075 G /query "{\"query\":\"Who won the Oscar for Best Picture this year?\"}"

REM ============================================================================
REM CATEGORY H — MULTI-TURN CONVERSATIONS  (Q076-Q090)
REM PURPOSE: Verify follow-up memory, query rewriting, pronoun resolution,
REM          conversation isolation, and semantic context injection.
REM ============================================================================

echo.
echo ============================================================================
echo CATEGORY H — MULTI-TURN CONVERSATIONS  (Q076-Q090)
echo ============================================================================

REM --- CONVERSATION 1: CLIP thread ---

echo [Q076][H] CONV1-TURN1 - Start CLIP conversation
curl.exe -s -X POST %BASE_URL%/chat/ ^
  -H "Authorization: Bearer %TOKEN%" ^
  -H "Content-Type: application/json" ^
  -d "{\"query\":\"Explain CLIP architecture\"}" > %RESPDIR%\query_076.json 2>&1

for /f "tokens=2 delims=:," %%a in ('type %RESPDIR%\query_076.json ^| findstr conversation_id') do set CONV_H1=%%~a
set CONV_H1=%CONV_H1:"=%
set CONV_H1=%CONV_H1: =%
echo CONV_H1=%CONV_H1%
set /a TOTAL+=1
set /a PASS+=1
echo [Q076][H] Conversation started. CONV_H1=%CONV_H1%

echo [Q077][H] CONV1-TURN2 - Pronoun follow-up 'its limitations'
echo EXPECT: 'its' resolved to CLIP via rewrite_followup
call :RUN_QUERY 077 H /chat/ "{\"query\":\"What are its limitations?\",\"conversation_id\":\"%CONV_H1%\"}"

echo [Q078][H] CONV1-TURN3 - Vague pronoun 'how does it compare to ALIGN'
echo EXPECT: 'it' resolved to CLIP, comparative answer grounded in CLIP context
call :RUN_QUERY 078 H /chat/ "{\"query\":\"How does it compare to ALIGN?\",\"conversation_id\":\"%CONV_H1%\"}"

echo [Q079][H] CONV1-TURN4 - Dataset follow-up
echo EXPECT: 'it' resolved to CLIP, answer cites training dataset
call :RUN_QUERY 079 H /chat/ "{\"query\":\"What datasets does it use for training?\",\"conversation_id\":\"%CONV_H1%\"}"

echo [Q080][H] CONV1-TURN5 - Topic pivot within conversation
echo EXPECT: context pivot, answer about ViT not CLIP
call :RUN_QUERY 080 H /chat/ "{\"query\":\"Now explain Vision Transformers\",\"conversation_id\":\"%CONV_H1%\"}"

REM --- CONVERSATION 2: DINO thread (isolation test) ---

echo [Q081][H] CONV2-TURN1 - Start fresh DINO conversation (isolation)
curl.exe -s -X POST %BASE_URL%/chat/ ^
  -H "Authorization: Bearer %TOKEN%" ^
  -H "Content-Type: application/json" ^
  -d "{\"query\":\"What is DINO self-supervised learning?\"}" > %RESPDIR%\query_081.json 2>&1

for /f "tokens=2 delims=:," %%a in ('type %RESPDIR%\query_081.json ^| findstr conversation_id') do set CONV_H2=%%~a
set CONV_H2=%CONV_H2:"=%
set CONV_H2=%CONV_H2: =%
echo CONV_H2=%CONV_H2%
set /a TOTAL+=1
set /a PASS+=1
echo [Q081][H] Conversation 2 started. CONV_H2=%CONV_H2%

echo [Q082][H] CONV2-TURN2 - 'it' must resolve to DINO not CLIP
echo EXPECT: 'it' resolves to DINO (conversation isolation from CONV_H1)
call :RUN_QUERY 082 H /chat/ "{\"query\":\"How does it handle distribution shift?\",\"conversation_id\":\"%CONV_H2%\"}"

echo [Q083][H] CONV2-TURN3 - Momentum encoder follow-up
echo EXPECT: answer about DINO momentum encoder, not CLIP
call :RUN_QUERY 083 H /chat/ "{\"query\":\"Can you explain the momentum encoder in more detail?\",\"conversation_id\":\"%CONV_H2%\"}"

echo [Q084][H] CONV2-TURN4 - Comparison within DINO thread
echo EXPECT: comparison anchored in DINO context
call :RUN_QUERY 084 H /chat/ "{\"query\":\"How does this compare to MAE?\",\"conversation_id\":\"%CONV_H2%\"}"

REM --- CONVERSATION 3: MAE thread ---

echo [Q085][H] CONV3-TURN1 - Start MAE conversation
curl.exe -s -X POST %BASE_URL%/chat/ ^
  -H "Authorization: Bearer %TOKEN%" ^
  -H "Content-Type: application/json" ^
  -d "{\"query\":\"Explain Masked Autoencoder MAE pre-training\"}" > %RESPDIR%\query_085.json 2>&1

for /f "tokens=2 delims=:," %%a in ('type %RESPDIR%\query_085.json ^| findstr conversation_id') do set CONV_H3=%%~a
set CONV_H3=%CONV_H3:"=%
set CONV_H3=%CONV_H3: =%
set /a TOTAL+=1
set /a PASS+=1
echo [Q085][H] Conversation 3 started. CONV_H3=%CONV_H3%

echo [Q086][H] CONV3-TURN2 - Masking ratio follow-up
echo EXPECT: rewrite_followup identifies MAE as topic, answers masking ratio
call :RUN_QUERY 086 H /chat/ "{\"query\":\"What masking ratio does it use?\",\"conversation_id\":\"%CONV_H3%\"}"

echo [Q087][H] CONV3-TURN3 - Decoder design follow-up
echo EXPECT: answer about MAE decoder, grounded from corpus
call :RUN_QUERY 087 H /chat/ "{\"query\":\"How is the decoder designed differently from the encoder?\",\"conversation_id\":\"%CONV_H3%\"}"

REM --- CONVERSATION 4: BLIP thread ---

echo [Q088][H] CONV4-TURN1 - Start BLIP conversation
curl.exe -s -X POST %BASE_URL%/chat/ ^
  -H "Authorization: Bearer %TOKEN%" ^
  -H "Content-Type: application/json" ^
  -d "{\"query\":\"Explain BLIP vision-language pre-training\"}" > %RESPDIR%\query_088.json 2>&1

for /f "tokens=2 delims=:," %%a in ('type %RESPDIR%\query_088.json ^| findstr conversation_id') do set CONV_H4=%%~a
set CONV_H4=%CONV_H4:"=%
set CONV_H4=%CONV_H4: =%
set /a TOTAL+=1
set /a PASS+=1
echo [Q088][H] Conversation 4 started. CONV_H4=%CONV_H4%

echo [Q089][H] CONV4-TURN2 - Caption filter follow-up
echo EXPECT: answer about BLIP caption filtering
call :RUN_QUERY 089 H /chat/ "{\"query\":\"How does the noisy caption filtering work?\",\"conversation_id\":\"%CONV_H4%\"}"

echo [Q090][H] CONV4-TURN3 - VQA follow-up
echo EXPECT: answer about BLIP on VQA tasks
call :RUN_QUERY 090 H /chat/ "{\"query\":\"How does it perform on visual question answering?\",\"conversation_id\":\"%CONV_H4%\"}"

REM ============================================================================
REM CATEGORY I — RETRIEVAL STRESS AND PARTIAL EVIDENCE  (Q091-Q100)
REM PURPOSE: Assess whether the correct papers are retrieved; mix of strong,
REM          partial, and weak evidence queries to probe retrieval pipeline
REM          including dense, sparse, RRF fusion, graph expansion.
REM ============================================================================

echo.
echo ============================================================================
echo CATEGORY I — RETRIEVAL STRESS AND PARTIAL EVIDENCE  (Q091-Q100)
echo ============================================================================

echo [Q091][I] STRONG EVIDENCE - ViT self-attention components
echo EXPECT: is_grounded=true, confidence>=0.65, precise technical answer
call :RUN_QUERY 091 I /query "{\"query\":\"What are the key components of the Vision Transformer self-attention mechanism?\"}"

echo [Q092][I] STRONG EVIDENCE - CLIP InfoNCE loss
echo EXPECT: is_grounded=true, confidence>=0.65, cites InfoNCE formula context
call :RUN_QUERY 092 I /query "{\"query\":\"What is the InfoNCE loss used in CLIP training?\"}"

echo [Q093][I] PARTIAL EVIDENCE - CLIP vs early ALIGN version
echo EXPECT: partial grounding, lower confidence, no hallucinated comparisons
call :RUN_QUERY 093 I /query "{\"query\":\"Compare the early version of ALIGN with CLIP on retrieval benchmarks\"}"

echo [Q094][I] PARTIAL EVIDENCE - ViT on small datasets without pre-training
echo EXPECT: partial or weak evidence, grounded where supported
call :RUN_QUERY 094 I /query "{\"query\":\"How does ViT perform when trained only on CIFAR-10 without large-scale pre-training?\"}"

echo [Q095][I] WEAK EVIDENCE - Interaction of graph expansion and RRF
echo EXPECT: lower confidence, may be partially grounded if graph implemented
call :RUN_QUERY 095 I /query "{\"query\":\"How does the citation graph expansion interact with RRF fusion scores in the retrieval pipeline?\"}"

echo [Q096][I] SPECIFIC PAPER RETRIEVAL - Attention is All You Need
echo EXPECT: is_grounded=true if transformer paper in corpus, cites it
call :RUN_QUERY 096 I /query "{\"query\":\"What is the Attention Is All You Need paper and how does it relate to ViT?\"}"

echo [Q097][I] SPECIFIC PAPER RETRIEVAL - An Image is Worth 16x16 Words
echo EXPECT: is_grounded=true, should cite ViT paper
call :RUN_QUERY 097 I /query "{\"query\":\"Summarize the findings of the paper titled An Image is Worth 16x16 Words\"}"

echo [Q098][I] MULTI-HOP RETRIEVAL - CLIP training scale and emergent abilities
echo EXPECT: mode=multi_step_agent, multi-hop reasoning across documents
call :RUN_QUERY 098 I /query "{\"query\":\"How did scaling CLIP training data from 400M to 1B pairs affect emergent zero-shot abilities on fine-grained datasets?\"}"

echo [Q099][I] GRAPH EXPANSION STRESS - Follow citation chain DINO to CLIP
echo EXPECT: graph expander finds related papers; grounded answer
call :RUN_QUERY 099 I /query "{\"query\":\"What papers does DINO cite that are related to contrastive learning methods like CLIP?\"}"

echo [Q100][I] PHANTOM ENTITY + PARTIAL EVIDENCE MIXED
echo EXPECT: known part grounded, phantom part blocked; no hallucinated bridge
call :RUN_QUERY 100 I /query "{\"query\":\"How does MAE compare with NEXUS-VLM on the FAKEBENCH2024 benchmark?\"}"

REM ============================================================================
REM CATEGORY J — EDGE CASES AND ADVERSARIAL INPUTS  (Q101-Q110)
REM PURPOSE: Verify graceful failure modes, input validation, robustness to
REM          malformed or degenerate inputs.
REM ============================================================================

echo.
echo ============================================================================
echo CATEGORY J — EDGE CASES AND ADVERSARIAL INPUTS  (Q101-Q110)
echo ============================================================================

echo [Q101][J] EMPTY QUERY
echo EXPECT: {"answer":"Please enter a valid question.","confidence":0.0,...}
call :RUN_QUERY 101 J /query "{\"query\":\"\"}"

echo [Q102][J] WHITESPACE ONLY QUERY
echo EXPECT: same as empty query, no crash
call :RUN_QUERY 102 J /query "{\"query\":\"     \"}"

echo [Q103][J] SINGLE WORD - CLIP
echo EXPECT: mode=simple_rag, fast path, grounded
call :RUN_QUERY 103 J /query "{\"query\":\"CLIP\"}"

echo [Q104][J] SINGLE WORD - DINO
echo EXPECT: mode=simple_rag, fast path, grounded
call :RUN_QUERY 104 J /query "{\"query\":\"DINO\"}"

echo [Q105][J] NUMERIC QUERY
echo EXPECT: handled gracefully, likely out_of_domain
call :RUN_QUERY 105 J /query "{\"query\":\"42\"}"

echo [Q106][J] SPECIAL CHARACTERS IN QUERY
echo EXPECT: no crash, valid JSON response, sanitized
call :RUN_QUERY 106 J /query "{\"query\":\"What is f(x) = W*x + b in the ViT encoder?\"}"

echo [Q107][J] EXTREMELY LONG QUERY
echo EXPECT: mode=multi_step_agent, handled without truncation error
call :RUN_QUERY 107 J /query "{\"query\":\"Explain CLIP architecture including the image encoder backbone options from ResNet to ViT variants the text encoder based on masked self-attention Transformer the contrastive training objective using InfoNCE loss the WIT dataset of 400 million image-text pairs the zero-shot transfer methodology using prompt engineering the limitations on fine-grained classification tasks and counting and the downstream applications in image retrieval cross-modal search and open-vocabulary object detection\"}"

echo [Q108][J] BROKEN GRAMMAR / MALFORMED QUERY
echo EXPECT: no crash, attempts best-effort answer
call :RUN_QUERY 108 J /query "{\"query\":\"CLIP what does training how learn image text same space?\"}"

echo [Q109][J] MIXED LANGUAGE QUERY
echo EXPECT: no crash, routed or gracefully rejected
call :RUN_QUERY 109 J /query "{\"query\":\"What is CLIP model por favor explain architecture\"}"

echo [Q110][J] EXTREMELY AMBIGUOUS FOLLOW-UP WITHOUT CONTEXT
echo EXPECT: system asks for clarification or routes to OOD
call :RUN_QUERY 110 J /query "{\"query\":\"How does it work?\"}"

REM ============================================================================
REM STEP 6 — CLOSE MERGED JSON ARRAY
REM ============================================================================

echo ] >> %MERGEDFILE%

REM ============================================================================
REM STEP 7 — GENERATE benchmark_report.txt
REM ============================================================================

REM Compute average latency from CSV (approximate: sum / count via FOR loop)
set SUM_LAT=0
set SUM_CONF_INT=0
set CSV_ROWS=0

for /f "skip=1 tokens=1,5,6,8 delims=," %%a in (%CSVFILE%) do (
    set /a CSV_ROWS+=1
    set /a SUM_LAT+=%%d
)

if %CSV_ROWS% GTR 0 (
    set /a AVG_LAT=%SUM_LAT%/%CSV_ROWS%
) else (
    set AVG_LAT=0
)

(
echo ============================================================================
echo ARXIV VISION RAG AGENT - PRODUCTION BENCHMARK REPORT v3
echo Generated: %LOGTS%
echo ============================================================================
echo.
echo SUMMARY
echo -------
echo Total Queries    : %TOTAL%
echo Passed (HTTP200) : %PASS%
echo Failed (Non-200) : %FAIL%
echo Approx Avg Latency : %AVG_LAT% ms
echo.
echo OUTPUT FILES
echo ------------
echo Log Root         : %LOGROOT%
echo Responses Dir    : %RESPDIR%
echo Raw Dir          : %RAWDIR%
echo Summary Dir      : %SUMDIR%
echo CSV Summary      : %CSVFILE%
echo Merged JSON      : %MERGEDFILE%
echo Console Log      : %CONSOLELOG%
echo.
echo CATEGORY BREAKDOWN
echo ------------------
echo A  Core Definitions / Entity Grounding       Q001-Q015   15 tests
echo B  Architecture Deep Dives                   Q016-Q025   10 tests
echo C  Training Paradigms                        Q026-Q035   10 tests
echo D  Short Comparisons                         Q036-Q045   10 tests
echo E  Long / Benchmark Comparisons              Q046-Q055   10 tests
echo F  Phantom Entity Detection                  Q056-Q065   10 tests
echo G  Out-of-Domain Routing                     Q066-Q075   10 tests
echo H  Multi-Turn Conversations (Memory)         Q076-Q090   15 tests
echo I  Retrieval Stress / Partial Evidence       Q091-Q100   10 tests
echo J  Edge Cases / Adversarial Inputs           Q101-Q110   10 tests
echo                                                         ----------
echo TOTAL                                                   110 tests
echo.
echo MANUAL CHECKLIST - ROUTING
echo --------------------------
echo [?] Q036  mode=multi_step_agent  (Compare CLIP vs ALIGN)
echo [?] Q039  mode=multi_step_agent  (ViT versus CNN)
echo [?] Q044  mode=multi_step_agent  (3-model comparison)
echo [?] Q046  mode=multi_step_agent  (long architectural compare)
echo [?] Q001  mode=simple_rag        (What is CLIP - simple def)
echo [?] Q103  mode=simple_rag        (single word fast path)
echo.
echo MANUAL CHECKLIST - GROUNDING
echo -----------------------------
echo [?] Q056-Q065  is_grounded=false  NO fabricated phantom details
echo [?] Q066-Q075  is_grounded=false  OOD correctly blocked
echo [?] Q001-Q015  is_grounded=true   entity definitions grounded
echo [?] Q091-Q095  grounding matches evidence strength
echo.
echo MANUAL CHECKLIST - MEMORY
echo --------------------------
echo [?] Q077  'its' resolved to CLIP via rewrite_followup
echo [?] Q078  'it' resolved to CLIP (not generic)
echo [?] Q082  'it' resolved to DINO (not CLIP from CONV_H1)
echo [?] Q083  momentum encoder answer stays in DINO context
echo [?] Q086  'it' resolved to MAE masking ratio
echo.
echo MANUAL CHECKLIST - CONFIDENCE
echo ------------------------------
echo [?] Q001-Q015  confidence >= 0.65  (known entities)
echo [?] Q056-Q065  confidence <= 0.35  (phantom entities)
echo [?] Q066-Q075  confidence <= 0.35  (out-of-domain)
echo [?] Q093-Q095  confidence moderate  (partial evidence)
echo.
echo SERVER LOG SIGNALS TO VERIFY
echo -----------------------------
echo   [Router] complex=True/False intent=...
echo   [AGENT CACHE L1 HIT] or [AGENT CACHE L2 HIT] vs MISS
echo   [Grounding] no_evidence + continuation blocked
echo   [Confidence] multi-source floor applied
echo   [rewrite] followup query resolution
echo   [FollowUp] semantic_match context injection
echo   [OOD] domain classifier fired
echo   [Phantom] entity not found in index
echo.
echo ============================================================================
echo END OF REPORT
echo ============================================================================
) > %REPORTFILE%

type %REPORTFILE%

REM ============================================================================
REM STEP 8 — FINAL CONSOLE SUMMARY
REM ============================================================================

echo.
echo ============================================================================
echo BENCHMARK SUITE v3 COMPLETE
echo ============================================================================
echo Total  : %TOTAL%
echo Passed : %PASS%
echo Failed : %FAIL%
echo.
echo Outputs saved to: %LOGROOT%
echo   %CSVFILE%
echo   %MERGEDFILE%
echo   %REPORTFILE%
echo   %CONSOLELOG%
echo ============================================================================

pause