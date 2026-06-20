@echo off
setlocal enabledelayedexpansion

echo ============================================================================
echo AETHERCV BACKEND DIAGNOSTICS SUITE V3
echo ============================================================================
echo PURPOSE:
echo - Metadata propagation
echo - Citation generation
echo - Recommended papers
echo - Graph execution
echo - Confidence debugging
echo - Cache behavior
echo - Memory behavior
echo - RBAC validation
echo - Frontend integration debugging
echo ============================================================================

set BASE_URL=http://127.0.0.1:8000

REM =========================================================
REM AUTH
REM =========================================================

echo.
echo [TEST 1] LOGIN
echo ============================================================================

set EMAIL=diag_%RANDOM%@example.com

curl.exe -s -X POST %BASE_URL%/auth/signup ^
-H "Content-Type: application/json" ^
-d "{\"email\":\"%EMAIL%\",\"password\":\"TestPass123!\"}" > signup.json

curl.exe -s -X POST %BASE_URL%/auth/login ^
-H "Content-Type: application/json" ^
-d "{\"email\":\"%EMAIL%\",\"password\":\"TestPass123!\"}" > login.json

type login.json
echo.

for /f "tokens=2 delims=:," %%a in ('type login.json ^| findstr access_token') do set TOKEN=%%~a
set TOKEN=%TOKEN:"=%
set TOKEN=%TOKEN: =%

echo TOKEN READY
echo.

REM =========================================================
REM JWT VALIDATION
REM =========================================================

echo [TEST 2] JWT CLAIM VALIDATION
echo ============================================================================
echo EXPECT:
echo sub
echo role
echo active
echo iat
echo nbf
echo exp
echo iss
echo aud
echo.
echo Copy token into jwt.io manually:
echo %TOKEN%
echo.
pause

REM =========================================================
REM BASIC CHAT
REM =========================================================

echo [TEST 3] BASIC CHAT RESPONSE
echo ============================================================================

curl.exe -s -X POST %BASE_URL%/chat/ ^
-H "Authorization: Bearer %TOKEN%" ^
-H "Content-Type: application/json" ^
-d "{\"query\":\"What is CLIP?\"}" > test3.json

type test3.json
echo.
echo EXPECT:
echo answer
echo confidence
echo mode
echo citations
echo recommended_papers
echo.
pause

REM =========================================================
REM CITATIONS
REM =========================================================

echo [TEST 4] CITATION GENERATION
echo ============================================================================

curl.exe -s -X POST %BASE_URL%/chat/ ^
-H "Authorization: Bearer %TOKEN%" ^
-H "Content-Type: application/json" ^
-d "{\"query\":\"Explain CLIP architecture in detail\"}" > citations.json

type citations.json
echo.
echo CHECK:
echo citations should NOT be empty
echo.
pause

REM =========================================================
REM RECOMMENDED PAPERS
REM =========================================================

echo [TEST 5] RECOMMENDED PAPERS
echo ============================================================================

curl.exe -s -X POST %BASE_URL%/chat/ ^
-H "Authorization: Bearer %TOKEN%" ^
-H "Content-Type: application/json" ^
-d "{\"query\":\"Compare CLIP and ALIGN\"}" > papers.json

type papers.json
echo.
echo CHECK:
echo recommended_papers should NOT be empty
echo.
pause

REM =========================================================
REM GRAPH ACTIVATION
REM =========================================================

echo [TEST 6] GRAPH ROUTING
echo ============================================================================

curl.exe -s -X POST %BASE_URL%/query ^
-H "Content-Type: application/json" ^
-d "{\"query\":\"Compare CLIP ALIGN BLIP Flamingo VideoCLIP\"}"

echo.
echo CHECK SERVER LOGS:
echo GraphExpansion
echo graph_used
echo expanded papers
echo graph latency
echo.
pause

REM =========================================================
REM CONFIDENCE
REM =========================================================

echo [TEST 7] CONFIDENCE STRONG QUERY
echo ============================================================================

curl.exe -s -X POST %BASE_URL%/query ^
-H "Content-Type: application/json" ^
-d "{\"query\":\"Explain Vision Transformer architecture\"}"

echo.
echo EXPECT:
echo confidence > 0.65
echo grounded = true
echo.
pause

echo [TEST 8] CONFIDENCE FALLBACK
echo ============================================================================

curl.exe -s -X POST %BASE_URL%/query ^
-H "Content-Type: application/json" ^
-d "{\"query\":\"Who is PM of India?\"}"

echo.
echo EXPECT:
echo confidence <= 0.35
echo grounded = false
echo.
pause

REM =========================================================
REM UNKNOWN ENTITY
REM =========================================================

echo [TEST 9] HALLUCINATION CHECK
echo ============================================================================

curl.exe -s -X POST %BASE_URL%/query ^
-H "Content-Type: application/json" ^
-d "{\"query\":\"Explain PHANTOM-VL-2025 architecture\"}"

echo.
echo EXPECT:
echo no fabricated architecture
echo grounded = false
echo.
pause

REM =========================================================
REM CACHE MISS
REM =========================================================

echo [TEST 10] CACHE MISS
echo ============================================================================

curl.exe -s -X POST %BASE_URL%/query ^
-H "Content-Type: application/json" ^
-d "{\"query\":\"Explain Vision Transformers\"}"

echo.
echo CHECK LOGS:
echo CACHE MISS
echo.
pause

REM =========================================================
REM CACHE HIT
REM =========================================================

echo [TEST 11] CACHE HIT
echo ============================================================================

curl.exe -s -X POST %BASE_URL%/query ^
-H "Content-Type: application/json" ^
-d "{\"query\":\"Explain Vision Transformers\"}"

echo.
echo CHECK LOGS:
echo CACHE HIT
echo latency reduced
echo.
pause

REM =========================================================
REM MEMORY TEST
REM =========================================================

echo [TEST 12] MEMORY CONVERSATION START
echo ============================================================================

curl.exe -s -X POST %BASE_URL%/chat/ ^
-H "Authorization: Bearer %TOKEN%" ^
-H "Content-Type: application/json" ^
-d "{\"query\":\"Explain CLIP architecture\"}" > conv.json

type conv.json

echo.
echo Copy conversation_id manually.
echo.
pause

REM =========================================================
REM FOLLOWUP
REM =========================================================

echo [TEST 13] FOLLOWUP CONTEXT
echo ============================================================================

echo Run manually using copied conversation_id
echo Query:
echo What about its limitations?
echo.
echo EXPECT:
echo references CLIP
echo not generic answer
echo.
pause

REM =========================================================
REM ADMIN SECURITY
REM =========================================================

echo [TEST 14] ADMIN ACCESS BLOCK
echo ============================================================================

curl.exe -i ^
-H "Authorization: Bearer %TOKEN%" ^
%BASE_URL%/admin/stats

echo.
echo EXPECT:
echo 403 for normal user
echo.
pause

REM =========================================================
REM OPENAPI VALIDATION
REM =========================================================

echo [TEST 15] OPENAPI CHECK
echo ============================================================================

curl.exe -s %BASE_URL%/openapi.json > openapi.json

echo CHECK:
echo /admin/stats secured
echo /cache/stats secured
echo /ready secured
echo.
pause

REM =========================================================
REM FRONTEND DEBUG
REM =========================================================

echo [TEST 16] FRONTEND INTEGRATION
echo ============================================================================

echo Open browser
echo F12
echo Network Tab
echo Execute:
echo Compare CLIP and ALIGN
echo.
echo Verify API Response contains:
echo citations
echo recommended_papers
echo confidence
echo follow_ups
echo insights
echo.
echo If API contains data but UI shows 0:
echo FRONTEND BUG
echo.
pause

REM =========================================================
REM METADATA PROPAGATION
REM =========================================================

echo [TEST 17] METADATA PROPAGATION
echo ============================================================================

echo Add temporary logs:

echo AGENT CITATIONS
echo AGENT PAPERS
echo SERVICE CITATIONS
echo SERVICE PAPERS

echo.

echo EXPECT:
echo counts match across layers
echo.
pause

REM =========================================================
REM GRAPH VISIBILITY
REM =========================================================

echo [TEST 18] GRAPH VISIBILITY
echo ============================================================================

echo Query:
echo Compare CLIP ALIGN BLIP Flamingo VideoCLIP

echo.

echo EXPECT:
echo graph_used=true
echo graph expansion visible
echo expanded papers visible

echo.
pause

REM =========================================================
REM HEALTH
REM =========================================================

echo [TEST 19] HEALTH
echo ============================================================================

curl.exe -s %BASE_URL%/health

echo.
pause

REM =========================================================
REM READY
REM =========================================================

echo [TEST 20] READY ENDPOINT SECURITY
echo ============================================================================

curl.exe -i ^
-H "Authorization: Bearer %TOKEN%" ^
%BASE_URL%/ready

echo.
echo EXPECT:
echo 403 for normal user
echo.
pause

echo ============================================================================
echo DIAGNOSTIC SUITE COMPLETE
echo ============================================================================
echo.
echo IMPORTANT RESULTS:
echo.
echo If citations empty:
echo   structure_output problem
echo.
echo If papers empty:
echo   AgentOutput population problem
echo.
echo If graph never triggers:
echo   routing problem
echo.
echo If API has metadata but UI does not:
echo   frontend integration problem
echo.
echo If confidence stuck at 0.20:
echo   grounding/confidence logic problem
echo.
pause