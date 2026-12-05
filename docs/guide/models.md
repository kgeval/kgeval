# Models

Some qualities cannot be checked by rules, such as whether two names refer to the same
thing or whether a chunk states a fact. The six
[model metrics](metrics.md#model-metrics) ask a model instead, as do
[criteria](custom-metrics.md#check-a-criterion) of your own. Any model that
[LiteLLM](https://docs.litellm.ai/) supports works, from a hosted provider or a local
server.

## Choose a model

Name the model as LiteLLM does, `provider/model`. The API key comes from the provider's
environment variable, such as `OPENAI_API_KEY` or `ANTHROPIC_API_KEY`. The
[LiteLLM provider list](https://docs.litellm.ai/docs/providers) gives each provider's
model names and environment variables.

=== "CLI"

    ```console
    export OPENAI_API_KEY=<api-key>
    kgeval run --model openai/gpt-5-mini
    ```

=== "Python"

    ```python
    report = kgeval.evaluate(graph, model="openai/gpt-5-mini")
    ```

In Python, a model's name gives a [`Model`][kgeval.Model] with the default settings.
Create the `Model` yourself to change them, as the sections below show.

Choose a model from a different family than the one that extracted the graph, since a
model tends to accept its own output and repeat its own mistakes.

When the model gives no usable verdict for a unit, the report counts that unit as
undecided. The score then carries a confidence interval, since the decided units no
longer cover the population. When the model fails altogether, for example because the
API rejects the key, the metric fails with the error, and the other metrics still run.
Each finding includes the model's reason for its verdict.

### Request settings

Settings go into every request, such as a temperature or a seed for more repeatable
verdicts, or a reasoning effort:

=== "CLI"

    ```console
    kgeval run --model openai/gpt-5-mini --model-setting reasoning_effort=low
    ```

=== "Python"

    ```python
    model = kgeval.Model("openai/gpt-5-mini", reasoning_effort="low")
    ```

The settings other than [prices](#cost) become part of the model's name,
`openai/gpt-5-mini|reasoning_effort="low"`, so the cache and metric signatures tell the
same model with different settings apart.

## Local models

Local servers need no API key. Give their base URL with `--model-base-url`, or with the
provider's base URL variable, such as `HOSTED_VLLM_API_BASE`. Any other
OpenAI-compatible server works as the `hosted_vllm` provider when it needs no key, or
as the `openai` provider with its key in `OPENAI_API_KEY`:

```console
kgeval run --model hosted_vllm/<model> --model-base-url <base-url>
```

Small models give the most reliable verdicts when their JSON contains no extra
whitespace and no thinking. With vLLM:

```console
vllm serve Qwen/Qwen3-8B \
  --structured-outputs-config '{"backend": "xgrammar", "disable_any_whitespace": true}' \
  --default-chat-template-kwargs '{"enable_thinking": false}'
kgeval run --model hosted_vllm/Qwen/Qwen3-8B --model-base-url <base-url>
```

## Sampling

All model metrics except `vocabulary_resolution` check a sample of at most 100 units,
so the cost stays bounded however large the graph is. `vocabulary_resolution` checks
every term.

The sample depends only on the seed and the content of each unit. The same graph gets
the same sample on every run, and so does a rebuilt graph with the same content. When
the sample is smaller than the population, the score comes with a 95% Wilson score
interval.

| Option          | Default | Description                                    |
| --------------- | ------- | ---------------------------------------------- |
| `--sample-size` | 100     | The most units each sampled metric checks.     |
| `--seed`        | 0       | The seed that selects which units are sampled. |

In Python, set them on each metric, such as `kgeval.FactAccuracy(sample_size=200)`. A
[suite](metrics.md#settings) can also set them for each metric.

## Caching

KGEval keeps every verdict in `.kgeval_cache/verdicts.sqlite` in the working directory,
so a rerun gives the same scores without calling the model again. Git ignores the
folder. In CI, keep the folder between runs with the CI service's cache to reuse the
verdicts there too.

Verdicts are keyed by the model's name, the prompt, and the expected verdict format, so
a different model or prompt never reuses them. Delete the file to ask again.

To keep verdicts in another file, or none:

=== "CLI"

    ```console
    kgeval run --model <model> --model-cache <file>
    kgeval run --model <model> --no-model-cache
    ```

=== "Python"

    ```python
    model = kgeval.Model("<model>", cache="<file>")
    model = kgeval.Model("<model>", cache=None)
    ```

## Cost

The report gives the model's cost for the evaluation in US dollars. The cost comes from
a server running LiteLLM's proxy when one reports it, or else from the prices that the
installed LiteLLM lists. Verdicts from the cache cost nothing. The report leaves the
cost out for a model with no price, such as a model on a local server.

To price such a model, or to use your own rates, set LiteLLM's `input_cost_per_token` and
`output_cost_per_token`, or `cost_per_second`, as request settings:

=== "CLI"

    ```console
    kgeval run --model <model> \
      --model-setting input_cost_per_token=<price> \
      --model-setting output_cost_per_token=<price>
    ```

=== "Python"

    ```python
    model = kgeval.Model("<model>", input_cost_per_token=<price>, output_cost_per_token=<price>)
    ```

For a Bedrock application inference profile, name the model it serves and set the
profile's ARN as the `model_id` setting, so that LiteLLM prices it as that model.
