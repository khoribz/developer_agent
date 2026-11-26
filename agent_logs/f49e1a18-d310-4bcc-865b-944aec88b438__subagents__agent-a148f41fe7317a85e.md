# Session log: agent-a148f41fe7317a85e

## User

Fetch https://platform.openai.com/docs/pricing (if it fails, try https://openai.com/api/pricing/). I need: the list of current text models available via the API with their price per 1M input tokens, cached input tokens, and output tokens (Standard tier). Identify the cheapest models that support function/tool calling via the Chat Completions API (/v1/chat/completions). Also note any info about prompt caching (automatic? minimum prompt length? discount) if present on the page. Report exact model IDs and numbers as shown on the page, and say which URL you actually read.

### Tool call: WebFetch

```
{
  "url": "https://platform.openai.com/docs/pricing",
  "prompt": "List every text model shown on this pricing page with its exact model ID and its Standard tier prices per 1M tokens: input, cached input, and output. Also list which models are marked as supporting function calling / tool calling, and any notes about prompt caching (automatic or not, minimum prompt length, discount amount). Quote exact numbers and labels as shown."
}
```

### Tool result

```
REDIRECT DETECTED: The URL redirects to a location that was not fetched automatically.

    Original URL: https://platform.openai.com/docs/pricing
    Redirect URL (from the server's Location header — server-supplied, not verified): https://developers.openai.com/api/docs/pricing
    Status: 301 Moved Permanently
```

## Agent

The original URL returned a 301 redirect to developers.openai.com, which looks like the same OpenAI pricing page at its new location. I'll read that target.

### Tool call: WebFetch

```
{
  "url": "https://developers.openai.com/api/docs/pricing",
  "prompt": "List every text model shown on this pricing page with its exact model ID and its Standard tier prices per 1M tokens: input, cached input, and output. Also list which models are marked as supporting function calling / tool calling, and any notes about prompt caching (automatic or not, minimum prompt length, discount amount). Quote exact numbers and labels as shown."
}
```

### Tool result

```
Fetched https://developers.openai.com/api/docs/pricing from a non-preapproved source (HTTP 200 OK, text/markdown, 26102 characters).
<fetched-web-content>
# Pricing

> For the complete documentation index, see [llms.txt](/llms.txt). Markdown versions of documentation pages are available by appending `.md` to the page URL.

<a id="astra"></a>
<a id="latest-models"></a>






Flagship models





Speed



    Prices per 1M tokens.



Standard



### Standard pricing data

| Model | Short context input | Short context output | Short context cached input | Short context 30m write | Short context 12h write | Long context input | Long context output | Long context cached input | Long context 30m write | Long context 12h write |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| gpt-6.2-astra | $8.00 | $40.00 | $0.40 | $10.00 | $20.00 | $16.00 | $60.00 | $0.80 | $20.00 | $40.00 |
| gpt-6.2-sol | $2.00 | $10.00 | $0.10 | $2.50 | $5.00 | $4.00 | $15.00 | $0.20 | $5.00 | $10.00 |
| gpt-6-astra | $10.00 | $50.00 | $1.00 | $12.50 | $25.00 | $20.00 | $75.00 | $2.00 | $25.00 | $50.00 |
| gpt-6.1-sol | $2.00 | $10.00 | $0.10 | $2.50 | $5.00 | $4.00 | $15.00 | $0.20 | $5.00 | $10.00 |
| gpt-6.1-terra | $1.00 | $5.00 | $0.05 | $1.25 | $2.50 | $2.00 | $7.50 | $0.10 | $2.50 | $5.00 |
| gpt-6-luna | $0.10 | $0.50 | $0.01 | $0.125 | $0.25 | $0.20 | $0.75 | $0.02 | $0.25 | $0.50 |
| gpt-6-sol | $2.00 | $10.00 | $0.20 | $2.50 | $5.00 | $4.00 | $15.00 | $0.40 | $5.00 | $10.00 |
| gpt-5.6-sol | $4.00 | $20.00 | $0.40 | $5.00 | $10.00 | $8.00 | $30.00 | $0.80 | $10.00 | $20.00 |
| gpt-5.6-terra | $2.00 | $12.00 | $0.20 | $2.50 | $5.00 | $4.00 | $18.00 | $0.40 | $5.00 | $10.00 |
| gpt-5.6-luna | $0.20 | $1.20 | $0.02 | $0.25 | $0.50 | $0.40 | $1.80 | $0.04 | $0.50 | $1.00 |
| gpt-5.5 (<272K context length) | $5.00 | $30.00 | $0.50 | - | - | $10.00 | $45.00 | $1.00 | - | - |
| gpt-5.5-pro (<272K context length) | $30.00 | $180.00 | - | - | - | $60.00 | $2
... [truncated 24280 chars]
```

### Tool call: SubagentHandback

```
{
  "message": "Source read: https://developers.openai.com/api/docs/pricing (HTTP 200, text/markdown). The original https://platform.openai.com/docs/pricing returned a 301 Moved Permanently to this URL, so I followed it. I did not need the openai.com fallback.\n\nPrices are USD per 1M tokens, Standard tier, short context (<=272K input tokens). Listed as Input / Cached input / Output.\n\nFlagship table (\"Standard pricing data\", short context):\n- gpt-6.2-astra: $8.00 / $0.40 / $40.00\n- gpt-6.2-sol: $2.00 / $0.10 / $10.00\n- gpt-6-astra: $10.00 / $1.00 / $50.00\n- gpt-6.1-sol: $2.00 / $0.10 / $10.00\n- gpt-6.1-terra: $1.00 / $0.05 / $5.00\n- gpt-6-luna: $0.10 / $0.01 / $0.50\n- gpt-6-sol: $2.00 / $0.20 / $10.00\n- gpt-5.6-sol: $4.00 / $0.40 / $20.00\n- gpt-5.6-terra: $2.00 / $0.20 / $12.00\n- gpt-5.6-luna: $0.20 / $0.02 / $1.20\n- gpt-5.5 (<272K): $5.00 / $0.50 / $30.00\n- gpt-5.5-pro (<272K): $30.00 / - / $180.00\n- gpt-5.4 (<272K): $2.50 / $0.25 / $15.00\n- gpt-5.4-pro (<272K): $30.00 / - / $180.00\n\nSecond Standard table (no separate heading; columns Input / Output / Cached input):\n- gpt-5.4-mini: $0.75 / $4.50 / $0.075\n- gpt-5.4-nano: $0.20 / $1.25 / $0.02\n- gpt-5.2: $1.75 / $14.00 / $0.175\n- gpt-5.2-pro: $21.00 / $168.00 / -\n- gpt-5.1: $1.25 / $10.00 / $0.125\n- gpt-5: $1.25 / $10.00 / $0.125\n- gpt-5-mini: $0.25 / $2.00 / $0.025\n- gpt-5-nano: $0.05 / $0.40 / $0.005\n- gpt-5-pro: $15.00 / $120.00 / -\n- gpt-4.1: $2.00 / $8.00 / $0.50\n- gpt-4.1-mini: $0.40 / $1.60 / $0.10\n- gpt-4o: $2.50 / $10.00 / $1.25\n- gpt-4o-mini: $0.15 / $0.60 / $0.075\n- o3-pro: $20.00 / $80.00 / -\n- o3: $2.00 / $8.00 / $0.50\n\nCheapest text models by input price (Standard, from the page):\n1. gpt-5-nano: $0.05 input / $0.005 cached / $0.40 output\n2. gpt-6-luna: $0.10 / $0.01 / $0.50\n3. gpt-4o-mini: $0.15 / $0.075 / $0.60\n4. gpt-5.6-luna: $0.20 / $0.02 / $1.20\n5. gpt-5.4-nano: $0.20 / $0.02 / $1.25\n6. gpt-5-mini: $0.25 / $0.025 / $2.00\n\nTool/function calling and Chat C
... [truncated 1383 chars]
```

### Tool result

```
{"success":true,"message":"Report delivered to your caller."}
```
