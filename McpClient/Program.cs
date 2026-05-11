using System.Net.Http.Json;
using System.Text.Json;
using System.Text.Json.Serialization;

var ollamaUrl = "http://localhost:11434/api/chat";
var mcpUrl = "http://localhost:5263/mcp";

var http = new HttpClient();

var messages = new List<Message>
{
    new("user", "What time is it?", string.Empty, [])
};

// 1. Load MCP tools
var tools = await GetMcpTools();

// 2. Convert to Ollama tools
var ollamaTools = tools.Select(t =>
{
    var definition = new { type = "object", properties = new { } };

    var parameters = t.input_schema is null
        ? definition
        : JsonSerializer.Deserialize(t.input_schema.Value.GetRawText(), definition.GetType());
        
    return new
    {
        type = "function",
        function = new
        {
            t.name,
            t.description,
            parameters
        }
    };
}).ToList();

// 3. Agent loop
/*while (true)
{
    var response = await CallOllama(messages, ollamaTools);

    var msg = response.Message;
    
    messages.Add(msg);

    if (msg.ToolCalls.Count > 0)
    {
        foreach (var call in msg.ToolCalls)
        {
            var result = await CallMcpTool(call.Function.Name, call.Function.Arguments);

            messages.Add(new Message("tool", result, string.Empty, []));
        }
    }

    foreach (var message in messages)
    {
        Console.WriteLine($"{message.Thinking}");
        Console.WriteLine($"{message.Content}");
    }
    break;
}*/

while (true)
{
    string fullText = "";
    ToolCall? toolCall = null;

    await foreach (var chunk in StreamOllama(messages, ollamaTools))
    {
        if (chunk.Message?.Thinking != null)
        {
            Console.Write(chunk.Message.Thinking);
            fullText += chunk.Message.Thinking;
        }
        if (chunk.Message?.Content != null)
        {
            Console.Write(chunk.Message.Content);
            fullText += chunk.Message.Content;
        }

        if (chunk.Message?.ToolCalls != null)
        {
            toolCall = chunk.Message.ToolCalls.First();
        }

        if (chunk.Done)
            break;
    }

    Console.WriteLine();

    if (toolCall != null)
    {
        var result = await CallMcpTool(
            toolCall.Function.Name,
            toolCall.Function.Arguments
        );

        messages.Add(new Message("tool", result, string.Empty, []));
    }
    
    foreach (var message in messages)
    {
        Console.WriteLine($"{message.Thinking}");
        Console.WriteLine($"{message.Content}");
    }

    break;
}

async Task<List<McpTool>> GetMcpTools()
{
    var req = new
    {
        jsonrpc = "2.0",
        id = 1,
        method = "tools/list"
    };

    var res = await http.PostAsJsonAsync(mcpUrl, req);
    var json = await res.Content.ReadAsStringAsync();

    var doc = JsonDocument.Parse(json);
    var tools = doc.RootElement
        .GetProperty("result")
        .GetProperty("tools");

    return tools.Deserialize<List<McpTool>>()!;
}

async Task<OllamaChatResponse> CallOllama(List<Message> messages, object tools)
{
    var req = new
    {
        model = "qwen3.5:0.8b",
        messages,
        tools,
        stream = false
    };

    var res = await http.PostAsJsonAsync(ollamaUrl, req);
    var json = await res.Content.ReadAsStringAsync();

    return JsonSerializer.Deserialize<OllamaChatResponse>(json)!;
}

async Task<string> CallMcpTool(string name, Dictionary<string, object> argsJson)
{
    var req = new
    {
        jsonrpc = "2.0",
        id = 2,
        method = "tools/call",
        @params = new
        {
            name = name,
            arguments = argsJson
        }
    };

    var res = await http.PostAsJsonAsync(mcpUrl, req);
    var json = await res.Content.ReadAsStringAsync();

    var doc = JsonDocument.Parse(json);

    var content = doc.RootElement
        .GetProperty("result")
        .GetProperty("content")[0]
        .GetProperty("text")
        .GetString();

    return content!;
}

async IAsyncEnumerable<OllamaChunk> StreamOllama(
    List<Message> messages,
    object tools)
{
    var req = new
    {
        model = "qwen3.5:0.8b",
        messages = messages,
        tools = tools,
        think = true,
        stream = true
    };

    var httpRequest = new HttpRequestMessage(HttpMethod.Post, ollamaUrl)
    {
        Content = JsonContent.Create(req)
    };

    var response = await http.SendAsync(
        httpRequest,
        HttpCompletionOption.ResponseHeadersRead
    );

    using var stream = await response.Content.ReadAsStreamAsync();
    using var reader = new StreamReader(stream);

    while (!reader.EndOfStream)
    {
        var line = await reader.ReadLineAsync();

        if (string.IsNullOrWhiteSpace(line))
            continue;

        var chunk = JsonSerializer.Deserialize<OllamaChunk>(line);
        yield return chunk!;
    }
}

/*record Message(
    [property: JsonPropertyName("role")] string role,
    [property: JsonPropertyName("content")] string content,
    [property: JsonPropertyName("name")] string? name = null
);*/

record McpTool(
    string name,
    string description,
    JsonElement? input_schema
);

/*record OllamaResponse(MessageResponse message);

record MessageResponse(
    string role,
    string content,
    List<ToolCall>? tool_calls
);

record ToolCall(FunctionCall function);

record FunctionCall(string name, string arguments);*/

record OllamaChunk(
    [property: JsonPropertyName("message")] Message Message,
    [property: JsonPropertyName("done")] bool Done = false
);

public record OllamaChatResponse(
    [property: JsonPropertyName("model")] string Model,
    [property: JsonPropertyName("created_at")] DateTime CreatedAt,
    [property: JsonPropertyName("message")] Message Message,
    [property: JsonPropertyName("done")] bool Done,
    [property: JsonPropertyName("done_reason")] string DoneReason,
    [property: JsonPropertyName("total_duration")] long TotalDuration,
    [property: JsonPropertyName("load_duration")] long LoadDuration,
    [property: JsonPropertyName("prompt_eval_count")] int PromptEvalCount,
    [property: JsonPropertyName("prompt_eval_duration")] long PromptEvalDuration,
    [property: JsonPropertyName("eval_count")] int EvalCount,
    [property: JsonPropertyName("eval_duration")] long EvalDuration
);

public record Message(
    [property: JsonPropertyName("role")] string Role,
    [property: JsonPropertyName("content")] string Content,
    [property: JsonPropertyName("thinking")] string Thinking,
    [property: JsonPropertyName("tool_calls")] List<ToolCall> ToolCalls
);

public record ToolCall(
    [property: JsonPropertyName("id")] string Id,
    [property: JsonPropertyName("function")] Function Function
);

public record Function(
    [property: JsonPropertyName("index")] int Index,
    [property: JsonPropertyName("name")] string Name,
    [property: JsonPropertyName("arguments")] Dictionary<string, object> Arguments
);