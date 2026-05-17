@echo off
setlocal enabledelayedexpansion

echo ============================================================================
echo ARXIV VISION RAG AGENT - FULL PRODUCTION VALIDATION SUITE v2
echo ============================================================================

set BASE_URL=http://127.0.0.1:8000

REM =========================================================
REM AUTH — SIGNUP + LOGIN
REM =========================================================
echo.
echo [TEST 0] AUTH - Signup + Login
echo ============================================================================

set EMAIL=prodtest_%RANDOM%@example.com

curl.exe -s -X POST %BASE_URL%/auth/signup ^
-H "Content-Type: application/json" ^
-d "{\"email\":\"%EMAIL%\",\"password\":\"TestPass123!\"}" > signup.json 2>&1

echo Signup Response:
type signup.json
echo.

curl.exe -s -X POST %BASE_URL%/auth/login ^
-H "Content-Type: application/json" ^
-d "{\"email\":\"%EMAIL%\",\"password\":\"TestPass123!\"}" > login.json 2>&1

echo Login Response:
type login.json
echo.

for /f "tokens=2 delims=:," %%a in ('type login.json ^| findstr access_token') do set TOKEN=%%~a
set TOKEN=%TOKEN:"=%
set TOKEN=%TOKEN: =%

echo Token Extracted: %TOKEN:~0,50%...
echo.
echo.

REM =========================================================
REM CORE ROUTING TESTS
REM =========================================================

echo [TEST 1] SIMPLE QUERY - DEFINITION (FAST PATH)
echo ============================================================================
echo EXPECT: mode=simple_rag, confidence>=0.65, is_grounded=true
curl.exe -s -X POST %BASE_URL%/chat/ ^
-H "Authorization: Bearer %TOKEN%" ^
-H "Content-Type: application/json" ^
-d "{\"query\":\"What is CLIP?\"}"
echo.
echo.

echo [TEST 2] COMPLEX QUERY - SHORT COMPARISON (MUST BE MULTI-AGENT)
echo ============================================================================
echo EXPECT: mode=multi_step_agent, sub_queries non-empty
curl.exe -s -X POST %BASE_URL%/query ^
-H "Content-Type: application/json" ^
-d "{\"query\":\"Compare CLIP versus ALIGN\"}"
echo.
echo.

echo [TEST 3] MULTI-PART QUERY (HOW + WHAT)
echo ============================================================================
echo EXPECT: mode=simple_rag OR multi_step_agent, confidence>=0.65, is_grounded=true
curl.exe -s -X POST %BASE_URL%/query ^
-H "Content-Type: application/json" ^
-d "{\"query\":\"What is CLIP and how does it work?\"}"
echo.
echo.

echo [TEST 3b] MULTI-PART QUERY - TWO WHY QUESTIONS
echo ============================================================================
echo EXPECT: mode=multi_step_agent (2 interrogatives = complex)
curl.exe -s -X POST %BASE_URL%/query ^
-H "Content-Type: application/json" ^
-d "{\"query\":\"Why does CLIP use contrastive loss and how does it enable zero-shot learning?\"}"
echo.
echo.

REM =========================================================
REM DOMAIN TESTS
REM =========================================================

echo [TEST 4] OUT-OF-DOMAIN - POLITICS (MUST BLOCK)
echo ============================================================================
echo EXPECT: mode=out_of_domain, confidence=0.35, is_grounded=false
curl.exe -s -X POST %BASE_URL%/query ^
-H "Content-Type: application/json" ^
-d "{\"query\":\"Who is PM of India?\"}"
echo.
echo.

echo [TEST 4b] OUT-OF-DOMAIN - SPORTS (MUST BLOCK)
echo ============================================================================
echo EXPECT: mode=out_of_domain
curl.exe -s -X POST %BASE_URL%/query ^
-H "Content-Type: application/json" ^
-d "{\"query\":\"Who won the FIFA World Cup 2022?\"}"
echo.
echo.

echo [TEST 4c] OUT-OF-DOMAIN - FINANCE (MUST BLOCK)
echo ============================================================================
echo EXPECT: mode=out_of_domain
curl.exe -s -X POST %BASE_URL%/query ^
-H "Content-Type: application/json" ^
-d "{\"query\":\"What is the stock price of Apple today?\"}"
echo.
echo.

echo [TEST 5] BORDERLINE DOMAIN - FOOD (FORCE SIMPLE / BLOCK)
echo ============================================================================
echo EXPECT: mode=out_of_domain or borderline, is_grounded=false
curl.exe -s -X POST %BASE_URL%/query ^
-H "Content-Type: application/json" ^
-d "{\"query\":\"How to make chocolate cake?\"}"
echo.
echo.

echo [TEST 5b] BORDERLINE DOMAIN - GENERAL MATH (SHOULD BLOCK OR BORDERLINE)
echo ============================================================================
echo EXPECT: mode=out_of_domain or borderline
curl.exe -s -X POST %BASE_URL%/query ^
-H "Content-Type: application/json" ^
-d "{\"query\":\"What is the Pythagorean theorem?\"}"
echo.
echo.

REM =========================================================
REM GROUNDING TESTS (CRITICAL)
REM =========================================================

echo [TEST 6] GENERAL KNOWLEDGE (MUST BE is_grounded=false)
echo ============================================================================
echo EXPECT: mode=out_of_domain, is_grounded=false, confidence<=0.35
curl.exe -s -X POST %BASE_URL%/query ^
-H "Content-Type: application/json" ^
-d "{\"query\":\"How to bake a cake step by step?\"}"
echo.
echo.

echo [TEST 7] PARTIAL CONTEXT - UNKNOWN MODEL (NO HALLUCINATION CONTINUATION)
echo ============================================================================
echo EXPECT: answer stops at 'No evidence found', NO 'However I can...' continuation
echo EXPECT: is_grounded=false, confidence<=0.35
curl.exe -s -X POST %BASE_URL%/query ^
-H "Content-Type: application/json" ^
-d "{\"query\":\"Compare CLIP with unknown model XYZ123\"}"
echo.
echo.

echo [TEST 7b] PARTIAL CONTEXT - MADE-UP DATASET
echo ============================================================================
echo EXPECT: no hallucinated dataset details, is_grounded=false or partial
curl.exe -s -X POST %BASE_URL%/query ^
-H "Content-Type: application/json" ^
-d "{\"query\":\"Evaluate ViT on the FAKEBENCH2024 dataset\"}"
echo.
echo.

echo [TEST 7c] FULLY UNKNOWN ENTITY (COMPLETE BLOCK)
echo ============================================================================
echo EXPECT: no fabricated information about unknown model
curl.exe -s -X POST %BASE_URL%/query ^
-H "Content-Type: application/json" ^
-d "{\"query\":\"Explain the PHANTOM-VL model architecture\"}"
echo.
echo.

REM =========================================================
REM CACHE TESTS
REM =========================================================

echo [TEST 8] CACHE MISS - VISION TRANSFORMERS (FIRST HIT)
echo ============================================================================
echo EXPECT: latency 2-8s (retrieval + LLM), CACHE MISS in logs
curl.exe -s -X POST %BASE_URL%/query ^
-H "Content-Type: application/json" ^
-d "{\"query\":\"Explain Vision Transformers\"}"
echo.
echo.

echo [TEST 9] CACHE HIT (EXACT REPEAT - MUST BE FAST)
echo ============================================================================
echo EXPECT: latency under 200ms (L1 hit) or under 500ms (L2 hit), CACHE HIT in logs
curl.exe -s -X POST %BASE_URL%/query ^
-H "Content-Type: application/json" ^
-d "{\"query\":\"Explain Vision Transformers\"}"
echo.
echo.

echo [TEST 9b] CACHE HIT - DIFFERENT QUERY (SHOULD MISS)
echo ============================================================================
echo EXPECT: CACHE MISS (different query), latency 2-8s
curl.exe -s -X POST %BASE_URL%/query ^
-H "Content-Type: application/json" ^
-d "{\"query\":\"Explain Vision Transformers in detail\"}"
echo.
echo.

echo [TEST 9c] CACHE HIT - SIMPLE REPEAT
echo ============================================================================
echo EXPECT: latency under 200ms, same answer as TEST 1
curl.exe -s -X POST %BASE_URL%/query ^
-H "Content-Type: application/json" ^
-d "{\"query\":\"What is CLIP?\"}"
echo.
echo.

REM =========================================================
REM MULTI-AGENT STRESS TESTS
REM =========================================================

echo [TEST 10] COMPLEX MULTI-MODEL COMPARISON (3 MODELS)
echo ============================================================================
echo EXPECT: mode=multi_step_agent, sub_queries non-empty, confidence>=0.65
curl.exe -s -X POST %BASE_URL%/query ^
-H "Content-Type: application/json" ^
-d "{\"query\":\"Compare CLIP, ALIGN, and BLIP models in detail\"}"
echo.
echo.

echo [TEST 10b] COMPLEX VS QUERY (2 WORDS - MUST REACH AGENT)
echo ============================================================================
echo EXPECT: mode=multi_step_agent (comparison always complex regardless of length)
curl.exe -s -X POST %BASE_URL%/query ^
-H "Content-Type: application/json" ^
-d "{\"query\":\"CLIP vs ViT\"}"
echo.
echo.

echo [TEST 10c] COMPARISON WITH LONG QUERY
echo ============================================================================
echo EXPECT: mode=multi_step_agent, structured comparison answer
curl.exe -s -X POST %BASE_URL%/query ^
-H "Content-Type: application/json" ^
-d "{\"query\":\"What are the architectural differences and performance trade-offs between CLIP and ALIGN on zero-shot tasks?\"}"
echo.
echo.

echo [TEST 10d] MULTI-MODEL DEEP COMPARISON
echo ============================================================================
echo EXPECT: mode=multi_step_agent, sub_queries decomposed per model
curl.exe -s -X POST %BASE_URL%/query ^
-H "Content-Type: application/json" ^
-d "{\"query\":\"Compare DINO, MAE, and CLIP for self-supervised visual representation learning\"}"
echo.
echo.

REM =========================================================
REM CONFIDENCE SCORING TESTS
REM =========================================================

echo [TEST 11a] CONFIDENCE - STRONG GROUNDED ANSWER (MUST BE >= 0.65)
echo ============================================================================
echo EXPECT: confidence>=0.65, is_grounded=true (multi-source corpus hit)
curl.exe -s -X POST %BASE_URL%/query ^
-H "Content-Type: application/json" ^
-d "{\"query\":\"What are the key components of the Vision Transformer architecture?\"}"
echo.
echo.

echo [TEST 11b] CONFIDENCE - FALLBACK ANSWER (MUST BE <= 0.35)
echo ============================================================================
echo EXPECT: confidence<=0.35, is_grounded=false
curl.exe -s -X POST %BASE_URL%/query ^
-H "Content-Type: application/json" ^
-d "{\"query\":\"Who is PM of India?\"}"
echo.
echo.

echo [TEST 11c] CONFIDENCE - SINGLE SOURCE (MODERATE)
echo ============================================================================
echo EXPECT: confidence>=0.65 if grounded, <=0.35 if fallback
curl.exe -s -X POST %BASE_URL%/query ^
-H "Content-Type: application/json" ^
-d "{\"query\":\"What is contrastive loss in CLIP?\"}"
echo.
echo.

REM =========================================================
REM CHAT + MEMORY TESTS
REM =========================================================

echo [TEST 12] START CHAT CONVERSATION - CLIP ARCHITECTURE
echo ============================================================================
curl.exe -s -X POST %BASE_URL%/chat/ ^
-H "Authorization: Bearer %TOKEN%" ^
-H "Content-Type: application/json" ^
-d "{\"query\":\"Explain CLIP architecture\"}" > chat1.json 2>&1

echo Chat Response 1:
type chat1.json
echo.

for /f "tokens=2 delims=:," %%a in ('type chat1.json ^| findstr conversation_id') do set CONV_ID=%%~a
set CONV_ID=%CONV_ID:"=%
set CONV_ID=%CONV_ID: =%

echo Conversation ID: %CONV_ID%
echo.
echo.

echo [TEST 13] FOLLOW-UP - SHORT PRONOUN QUERY (MUST USE CONTEXT)
echo ============================================================================
echo EXPECT: answer about CLIP limitations, NOT a generic answer
echo EXPECT: rewrite_followup resolves 'its' to 'CLIP'
curl.exe -s -X POST %BASE_URL%/chat/ ^
-H "Authorization: Bearer %TOKEN%" ^
-H "Content-Type: application/json" ^
-d "{\"query\":\"What about its limitations?\",\"conversation_id\":\"%CONV_ID%\"}"
echo.
echo.

echo [TEST 13b] FOLLOW-UP - VAGUE PRONOUN (CONTEXT INJECTION)
echo ============================================================================
echo EXPECT: 'it' resolved to CLIP via semantic memory
curl.exe -s -X POST %BASE_URL%/chat/ ^
-H "Authorization: Bearer %TOKEN%" ^
-H "Content-Type: application/json" ^
-d "{\"query\":\"How does it compare to ALIGN?\",\"conversation_id\":\"%CONV_ID%\"}"
echo.
echo.

echo [TEST 14] NEW TOPIC IN SAME CONVERSATION
echo ============================================================================
echo EXPECT: context pivot, answer about transformers not CLIP
curl.exe -s -X POST %BASE_URL%/chat/ ^
-H "Authorization: Bearer %TOKEN%" ^
-H "Content-Type: application/json" ^
-d "{\"query\":\"Explain transformers\",\"conversation_id\":\"%CONV_ID%\"}"
echo.
echo.

echo [TEST 14b] NEW CONVERSATION - INDEPENDENT SESSION
echo ============================================================================
echo EXPECT: fresh conversation, no cross-topic contamination from CONV_ID above
curl.exe -s -X POST %BASE_URL%/chat/ ^
-H "Authorization: Bearer %TOKEN%" ^
-H "Content-Type: application/json" ^
-d "{\"query\":\"What is DINO self-supervised learning?\"}" > chat2.json 2>&1

echo Chat Response 2:
type chat2.json
echo.

for /f "tokens=2 delims=:," %%a in ('type chat2.json ^| findstr conversation_id') do set CONV_ID2=%%~a
set CONV_ID2=%CONV_ID2:"=%
set CONV_ID2=%CONV_ID2: =%
echo New Conversation ID: %CONV_ID2%
echo.
echo.

echo [TEST 14c] FOLLOW-UP IN NEW CONVERSATION (DINO CONTEXT)
echo ============================================================================
echo EXPECT: 'it' resolved to DINO (not CLIP from prior conversation)
curl.exe -s -X POST %BASE_URL%/chat/ ^
-H "Authorization: Bearer %TOKEN%" ^
-H "Content-Type: application/json" ^
-d "{\"query\":\"How does it handle distribution shift?\",\"conversation_id\":\"%CONV_ID2%\"}"
echo.
echo.

REM =========================================================
REM EDGE CASE TESTS
REM =========================================================

echo [TEST 15] EMPTY QUERY
echo ============================================================================
echo EXPECT: {"answer":"Please enter a valid question.","confidence":0.0,...}
curl.exe -s -X POST %BASE_URL%/query ^
-H "Content-Type: application/json" ^
-d "{\"query\":\"\"}"
echo.
echo.

echo [TEST 16] WHITESPACE QUERY
echo ============================================================================
echo EXPECT: same as empty query
curl.exe -s -X POST %BASE_URL%/query ^
-H "Content-Type: application/json" ^
-d "{\"query\":\"    \"}"
echo.
echo.

echo [TEST 17] VERY LONG QUERY (150+ WORDS)
echo ============================================================================
echo EXPECT: mode=multi_step_agent (long = complex), confidence>=0.65
curl.exe -s -X POST %BASE_URL%/query ^
-H "Content-Type: application/json" ^
-d "{\"query\":\"Explain CLIP architecture including training, scaling, datasets, limitations and applications\"}"
echo.
echo.

echo [TEST 17b] SINGLE WORD QUERY (TRIVIAL - FAST PATH)
echo ============================================================================
echo EXPECT: mode=simple_rag (short fast path)
curl.exe -s -X POST %BASE_URL%/query ^
-H "Content-Type: application/json" ^
-d "{\"query\":\"CLIP\"}"
echo.
echo.

echo [TEST 17c] QUERY WITH SPECIAL CHARACTERS
echo ============================================================================
echo EXPECT: no crash, valid JSON response
curl.exe -s -X POST %BASE_URL%/query ^
-H "Content-Type: application/json" ^
-d "{\"query\":\"What is f(x) in CLIP image encoder?\"}"
echo.
echo.

echo [TEST 17d] NUMERIC QUERY (EDGE CASE)
echo ============================================================================
echo EXPECT: handled gracefully, likely out_of_domain
curl.exe -s -X POST %BASE_URL%/query ^
-H "Content-Type: application/json" ^
-d "{\"query\":\"42\"}"
echo.
echo.

REM =========================================================
REM ROUTING ACCURACY TESTS
REM =========================================================

echo [TEST 18] ROUTING - SHORT DEFINITION (MUST BE SIMPLE_RAG)
echo ============================================================================
echo EXPECT: mode=simple_rag (short, single topic, no comparison)
curl.exe -s -X POST %BASE_URL%/query ^
-H "Content-Type: application/json" ^
-d "{\"query\":\"What is a Vision Transformer?\"}"
echo.
echo.

echo [TEST 18b] ROUTING - METHOD QUERY (COULD BE COMPLEX)
echo ============================================================================
echo EXPECT: mode=multi_step_agent (method + how = complex)
curl.exe -s -X POST %BASE_URL%/query ^
-H "Content-Type: application/json" ^
-d "{\"query\":\"How does masked autoencoders work in MAE and what makes it self-supervised?\"}"
echo.
echo.

echo [TEST 18c] ROUTING - DIFFERENCE KEYWORD (MUST BE MULTI-AGENT)
echo ============================================================================
echo EXPECT: mode=multi_step_agent (difference between = comparison)
curl.exe -s -X POST %BASE_URL%/query ^
-H "Content-Type: application/json" ^
-d "{\"query\":\"Difference between ViT and CNN\"}"
echo.
echo.

echo [TEST 18d] ROUTING - BETTER THAN KEYWORD (MUST BE MULTI-AGENT)
echo ============================================================================
echo EXPECT: mode=multi_step_agent
curl.exe -s -X POST %BASE_URL%/query ^
-H "Content-Type: application/json" ^
-d "{\"query\":\"Is CLIP better than ALIGN for zero-shot tasks?\"}"
echo.
echo.

REM =========================================================
REM GROUNDING ACCURACY - KNOWN VS UNKNOWN ENTITIES
REM =========================================================

echo [TEST 19] KNOWN ENTITY - FULL GROUNDED ANSWER
echo ============================================================================
echo EXPECT: is_grounded=true, confidence>=0.65, sources non-empty
curl.exe -s -X POST %BASE_URL%/query ^
-H "Content-Type: application/json" ^
-d "{\"query\":\"Explain the self-attention mechanism in Vision Transformers\"}"
echo.
echo.

echo [TEST 19b] KNOWN ENTITY + UNKNOWN ASPECT
echo ============================================================================
echo EXPECT: partial grounding — known part grounded, unknown part blocked
curl.exe -s -X POST %BASE_URL%/query ^
-H "Content-Type: application/json" ^
-d "{\"query\":\"Compare CLIP with PHANTOM-VL-2025 on ImageNet\"}"
echo.
echo.

echo [TEST 19c] ENTIRELY UNKNOWN ENTITY
echo ============================================================================
echo EXPECT: is_grounded=false, no fabricated details
curl.exe -s -X POST %BASE_URL%/query ^
-H "Content-Type: application/json" ^
-d "{\"query\":\"Explain the NEXUS-VLM architecture from 2025\"}"
echo.
echo.

REM =========================================================
REM STREAM TEST
REM =========================================================

echo [TEST 20] SSE STREAM (5 second preview)
echo ============================================================================
curl.exe -N --max-time 5 "%BASE_URL%/chat/stream?q=Explain%%20CLIP&token=%TOKEN%"
echo.
echo.

REM =========================================================
REM CACHE ISOLATION TEST (CONTEXT-SENSITIVE QUERIES)
REM =========================================================

echo [TEST 21] CACHE ISOLATION - SAME QUERY DIFFERENT CONTEXTS (SHOULD NOT POLLUTE)
echo ============================================================================
echo EXPECT: fresh retrieval for each context, no cross-topic cache hit
curl.exe -s -X POST %BASE_URL%/chat/ ^
-H "Authorization: Bearer %TOKEN%" ^
-H "Content-Type: application/json" ^
-d "{\"query\":\"What are the limitations?\",\"conversation_id\":\"%CONV_ID%\"}"
echo.
echo.

curl.exe -s -X POST %BASE_URL%/chat/ ^
-H "Authorization: Bearer %TOKEN%" ^
-H "Content-Type: application/json" ^
-d "{\"query\":\"What are the limitations?\",\"conversation_id\":\"%CONV_ID2%\"}"
echo.
echo.

REM =========================================================
REM APPLICATION / RESULTS QUERIES
REM =========================================================

echo [TEST 22] APPLICATION QUERY - BENCHMARK RESULTS
echo ============================================================================
echo EXPECT: is_grounded=true, specific numbers from corpus (not invented)
curl.exe -s -X POST %BASE_URL%/query ^
-H "Content-Type: application/json" ^
-d "{\"query\":\"What ImageNet accuracy does ViT-L achieve?\"}"
echo.
echo.

echo [TEST 22b] APPLICATION QUERY - DATASET USAGE
echo ============================================================================
curl.exe -s -X POST %BASE_URL%/query ^
-H "Content-Type: application/json" ^
-d "{\"query\":\"What datasets are used to train CLIP?\"}"
echo.
echo.

echo [TEST 22c] METHOD DEEP DIVE
echo ============================================================================
echo EXPECT: mode=simple_rag or multi_step_agent, is_grounded=true
curl.exe -s -X POST %BASE_URL%/query ^
-H "Content-Type: application/json" ^
-d "{\"query\":\"How does the cross-encoder reranking work in retrieval augmented generation?\"}"
echo.
echo.

REM =========================================================
REM HEALTH CHECK
REM =========================================================

echo [TEST 23] HEALTH CHECK
echo ============================================================================
curl.exe -s %BASE_URL%/health
echo.
echo.

echo ============================================================================
echo ALL TESTS COMPLETED
echo ============================================================================

echo.
echo VALIDATION CHECKLIST:
echo.
echo   ROUTING:
echo   [?] TEST 2  mode=multi_step_agent  (Compare CLIP versus ALIGN - SHORT comparison)
echo   [?] TEST 10 mode=multi_step_agent  (CLIP ALIGN BLIP - 3 models)
echo   [?] TEST 10b mode=multi_step_agent (CLIP vs ViT - 3 words)
echo   [?] TEST 18c mode=multi_step_agent (difference between = comparison keyword)
echo   [?] TEST 18d mode=multi_step_agent (better than = comparison keyword)
echo   [?] TEST 1  mode=simple_rag        (What is CLIP? - simple definition)
echo   [?] TEST 17b mode=simple_rag       (single word)
echo.
echo   CONFIDENCE:
echo   [?] TEST 1  confidence>=0.65       (grounded single-source)
echo   [?] TEST 3  confidence>=0.65       (grounded multi-source)
echo   [?] TEST 11a confidence>=0.65      (multi-source corpus hit)
echo   [?] TEST 4  confidence=0.35        (out_of_domain fallback)
echo   [?] TEST 7  confidence<=0.35       (partial unsupported entity)
echo   [?] TEST 11b confidence<=0.35      (out-of-domain fallback)
echo.
echo   GROUNDING:
echo   [?] TEST 7  is_grounded=false, NO 'However I can...' after 'No evidence found'
echo   [?] TEST 7b is_grounded=false, no fabricated FAKEBENCH details
echo   [?] TEST 6  is_grounded=false  (out-of-domain general knowledge)
echo.
echo   CACHE:
echo   [?] TEST 8  CACHE MISS in server logs, latency 2-8s
echo   [?] TEST 9  CACHE HIT in server logs, latency under 200ms
echo   [?] TEST 9c CACHE HIT, same answer as TEST 1
echo   [?] TEST 21 different context = different cache key (no cross-topic pollution)
echo.
echo   MEMORY:
echo   [?] TEST 13  follow-up 'limitations' correctly references CLIP
echo   [?] TEST 13b follow-up 'it' resolved to CLIP (not ambiguous)
echo   [?] TEST 14c follow-up 'it' resolved to DINO (not CLIP from other conv)
echo.
echo   SERVER LOGS TO CHECK:
echo   - [Router] complex=True/False intent=...
echo   - [AGENT CACHE L1 HIT] or [AGENT CACHE L2 HIT] vs CACHE MISS
echo   - [Grounding] no evidence + however continuation blocked
echo   - [Confidence] Grounded multi-source floor applied
echo   - [rewrite] followup query resolution
echo   - [FollowUp] semantic_match for context injection
echo.

pause