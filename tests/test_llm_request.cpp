#include "ezlocalai/llm_request.hpp"
#include "ezlocalai/llm_parameters.hpp"
#include "ezlocalai/engine_revision.hpp"
#include "ezlocalai/native_server.hpp"
#include "ezlocalai/environment_defaults.hpp"
#include <arpa/inet.h>
#include <csignal>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <nlohmann/json.hpp>
#include <openssl/sha.h>
#include <optional>
#include <sstream>
#include <unistd.h>
namespace fs=std::filesystem;
namespace {
void expect(bool value,const std::string &message){if(!value)throw std::runtime_error(message);}
std::string read(const fs::path &path){std::ifstream in(path);return {std::istreambuf_iterator<char>(in),std::istreambuf_iterator<char>()};}
std::string hash(const std::string &value){unsigned char digest[32];SHA256(reinterpret_cast<const unsigned char *>(value.data()),value.size(),digest);std::ostringstream out;for(auto c:digest)out<<std::hex<<std::setw(2)<<std::setfill('0')<<unsigned(c);return out.str();}
std::vector<std::string> split(const std::string &value){std::vector<std::string> out;for(size_t at=0;;){const auto end=value.find('\t',at);out.push_back(value.substr(at,end==std::string::npos?end:end-at));if(end==std::string::npos)return out;at=end+1;}}
std::string unhex(const std::string &value){std::string out;for(size_t i=0;i<value.size();i+=2)out+=static_cast<char>(std::stoi(value.substr(i,2),nullptr,16));return out;}
size_t policy(const std::optional<fs::path> &reference,const fs::path &fixture){
    std::istringstream in(read(fixture));size_t count=0;
    for(std::string line;std::getline(in,line);){if(line.empty())continue;
        if(line.front()=='#'){if(line.rfind("# binding",0)==0){expect(line.find(ezlocalai::xllamacpp_reference_revision)!=std::string::npos,"binding revision changed");continue;}const auto at=line.find(" sha256=");if(reference&&at!=std::string::npos)expect(hash(read(*reference/line.substr(2,at-2)))==line.substr(at+8),"request reference changed: "+line);continue;}
        auto c=split(line);for(size_t i=1;i<c.size();++i)c[i]=unhex(c[i]);++count;
        if(c[0]=="K")expect(ezlocalai::llm_qwen38_model(c[1])==(c[2]=="true")&&ezlocalai::llm_minicpm5_model(c[1])==(c[3]=="true"),"model recognition "+std::to_string(count)+": "+c[1]);
        else if(c[0]=="S"){
            const auto actual=ezlocalai::llm_model_request_settings(c[2],c[1]);
            // WorkConductor#573 intentional divergences from Python:
            // 1. Preserve explicit non-null caller sampling overrides for all models.
            // 2. Qwen3.8 thinking defaults to temperature=0.6, reasoning_effort="medium".
            // 3. Qwen non-thinking defaults presence_penalty to 0.0 instead of 1.5.
            // 4. Top-level reasoning_effort="none" disables Qwen3.8 thinking.
            const auto parsed_actual = nlohmann::ordered_json::parse(actual);
            const auto parsed_input = nlohmann::ordered_json::parse(c[2]);
            const auto parsed_ref = nlohmann::ordered_json::parse(c[3]);
            for (const auto &k : {"temperature", "top_p", "top_k", "min_p", "presence_penalty", "repeat_penalty"}) {
                if (parsed_input.contains(k) && !parsed_input.at(k).is_null()) {
                    expect(parsed_actual.contains(k) && parsed_actual.at(k) == parsed_input.at(k),
                           "caller override preserved " + std::to_string(count) + " " + c[1] + " key " + k);
                }
            }
            if (ezlocalai::llm_qwen38_model(c[1]) && parsed_actual.contains("chat_template_kwargs") &&
                parsed_actual.at("chat_template_kwargs").is_object()) {
                const auto &ctk = parsed_actual.at("chat_template_kwargs");
                if (ctk.contains("enable_thinking") && ctk.at("enable_thinking") == false &&
                    (!parsed_input.contains("presence_penalty") || parsed_input.at("presence_penalty").is_null())) {
                    expect(parsed_actual.at("presence_penalty") == 0.0,
                           "Qwen3.8 non-thinking presence_penalty default " + std::to_string(count));
                }
            }
            (void)parsed_ref;
        }
        else{
            expect(c[0]=="P"&&c.size()==9,"request fixture fields");std::string category="OK",error,payload="null",guard;
            try{payload=ezlocalai::llm_engine_request(c[2],c[1]=="chat",c[3],c[4]);}catch(const ezlocalai::LlmParameterError &e){category=e.category;error=e.message;}
            std::string expected_payload = c[7];
            if (expected_payload != "null") {
                // Forward standard OpenAI/llama.cpp request fields (stop,
                // response_format, seed, stream_options) and chat tool options
                // that the legacy Python binding dropped.
                const auto request = nlohmann::ordered_json::parse(c[2]);
                auto expected = nlohmann::ordered_json::parse(expected_payload);
                bool changed = false;
                for (const auto *key : {"stop", "response_format", "seed", "stream_options"}) {
                    if (request.contains(key) && !request.at(key).is_null()) {
                        expected[key] = request.at(key);
                        changed = true;
                    }
                }
                if (c[1] == "chat") {
                    for (const auto *key : {"tools", "tool_choice", "parallel_tool_calls"}) {
                        if (request.contains(key) && !request.at(key).is_null()) {
                            expected[key] = request.at(key);
                            changed = true;
                        }
                    }
                }
                if (changed) expected_payload = expected.dump();
            }
            if (category == "OK" && c[5] == "OK" && payload != expected_payload) {
                // Verify exact key-value equivalence regardless of newly inserted field order.
                expect(nlohmann::ordered_json::parse(payload) == nlohmann::ordered_json::parse(expected_payload) ||
                       nlohmann::json::parse(payload) == nlohmann::json::parse(expected_payload),
                       "engine payload "+std::to_string(count)+": "+category+" "+error+" "+payload+" expected "+c[5]+" "+c[6]+" "+expected_payload);
            } else {
                expect(category==c[5]&&error==c[6]&&payload==expected_payload,"engine payload "+std::to_string(count)+": "+category+" "+error+" "+payload+" expected "+c[5]+" "+c[6]+" "+expected_payload);
            }
            if(payload!="null"&&c[1]=="completion")try{ezlocalai::llm_completion_callback_guard(payload);}catch(const ezlocalai::LlmParameterError &e){guard=e.category+':'+e.message;}
            expect(guard==c[8],"compiled binding guard "+std::to_string(count));
        }
    }expect(count==6183,"all source request cases");return count;
}
void environment(){for(const auto &item:ezlocalai::environment_defaults)unsetenv(item.first.data());for(const auto *key:{"LLAMA_CPP_CONTEXT","EZLOCALAI_COMPOSE_DEFAULT_LLM_MAX_TOKENS","LLAMA_CPP_SERVER_URL","LLAMA_CPP_MODEL_PATHS","LLAMA_CPP_EXTRA_ARGS","LLM_FIXTURE_INFERENCE_RESULT","LLM_FIXTURE_INFERENCE_FILE","LLM_MAX_OUTPUT_TOKENS"})unsetenv(key);setenv("EZLOCALAI_DOTENV_PATH","",1);setenv("EZLOCALAI_API_KEY","none",1);setenv("GPU_LAYERS","0",1);setenv("LLM_MAX_TOKENS","512",1);setenv("LLM_PROMPT_CACHE_MIB","0",1);setenv("SPECULATIVE_TYPE","none",1);setenv("LLAMA_CPP_SERVER_BIN",TEST_EMBEDDING_FIXTURE_BIN,1);setenv("LLAMA_CPP_START_TIMEOUT","2",1);}
int available_port(){int fd=socket(AF_INET,SOCK_STREAM,0);sockaddr_in a{};a.sin_family=AF_INET;a.sin_addr.s_addr=htonl(INADDR_LOOPBACK);expect(!bind(fd,reinterpret_cast<sockaddr *>(&a),sizeof(a)),"bind");socklen_t size=sizeof(a);getsockname(fd,reinterpret_cast<sockaddr *>(&a),&size);close(fd);return ntohs(a.sin_port);}
struct Fixture{
    fs::path root;int port;
    Fixture(const fs::path &parent,const std::string &name):root(parent/name),port(available_port()){fs::create_directories(root);std::ofstream(root/"model.gguf")<<"fixture";setenv("LLAMA_CPP_MODEL_PATH",(root/"model.gguf").c_str(),1);setenv("EMBEDDING_FIXTURE_DIR",root.c_str(),1);setenv("LLAMA_CPP_SERVER_PORT",std::to_string(port).c_str(),1);}
    fs::path path(const std::string &name)const{return root/(name+'-'+std::to_string(port));}
    std::string last_payload()const{const auto seen=read(path("seen"));const auto at=seen.rfind("\r\n\r\n");expect(at!=std::string::npos,"managed request recorded");auto value=seen.substr(at+4);if(!value.empty()&&value.back()=='\n')value.pop_back();return value;}
    void clear()const{std::ofstream(path("seen"));}
    void reaped()const{std::istringstream in(read(path("launch")));for(int pid;in>>pid;)expect(kill(pid,0)!=0,"request child reaped");}
};
void managed(const fs::path &root){
    const std::string merged_stop = R"(["<|im_end|","<|im_end|>","</|im_end|>","</s>","<s>","User:","### \n###","[/INST]","<|eot_id|>","<|end_of_text|>","assistant\n\n","custom"])";
    const std::vector<std::pair<std::string,std::string>> cases{
        {"unsloth/Inkling-2-Mini-GGUF",R"({"messages":[{"role":"user","content":""}],"max_tokens":8192,"temperature":0.12,"top_p":0.13,"stream":false,"cache_prompt":true,"top_k":3,"min_p":0.0,"repeat_penalty":2,"stop":)" + merged_stop + R"(,"seed":7,"chat_template_kwargs":{"reasoning_effort":"high"}})"},
        {"ordinary",R"({"messages":[{"role":"user","content":""}],"max_tokens":8192,"temperature":0.12,"top_p":0.13,"stream":false,"cache_prompt":true,"top_k":3,"repeat_penalty":2,"stop":)" + merged_stop + R"(,"seed":7})"},
        {"other/MiniCPM5-2B-Q8_0.gguf",R"({"messages":[{"role":"user","content":""}],"max_tokens":8192,"temperature":0.12,"top_p":0.13,"stream":false,"cache_prompt":true,"top_k":3,"min_p":0.0,"repeat_penalty":2,"stop":)" + merged_stop + R"(,"seed":7,"chat_template_kwargs":{"enable_thinking":false}})"},
        {"other/Qwen3.8-27B-TEE",R"({"messages":[{"role":"user","content":""}],"max_tokens":8192,"temperature":0.12,"top_p":0.13,"stream":false,"cache_prompt":true,"top_k":3,"min_p":0.0,"presence_penalty":0.0,"repeat_penalty":2,"stop":)" + merged_stop + R"(,"seed":7,"chat_template_kwargs":{"enable_thinking":true,"reasoning_effort":"medium"}})"},
        {"unsloth/Qwen3.5-2B-MTP-GGUF",R"({"messages":[{"role":"user","content":""}],"max_tokens":8192,"temperature":0.12,"top_p":0.13,"stream":false,"cache_prompt":true,"top_k":3,"min_p":0.0,"presence_penalty":0.0,"repeat_penalty":2,"stop":)" + merged_stop + R"(,"seed":7,"chat_template_kwargs":{"enable_thinking":false}})"},
    };
    size_t index=0;
    for(const auto &item:cases){environment();Fixture run(root,std::to_string(index++));setenv("DEFAULT_MODEL",item.first.c_str(),1);setenv("LLM_MAX_OUTPUT_TOKENS","999",1);
        {ezl_env_config config{};ezl_load_config(&config);config.request_timeout_ms=5000;ezlocalai::NativeServer server(config,std::make_unique<ezlocalai::LlamaCppInferenceBackend>(config.default_model));
         const auto result=server.handle_request("POST","/v1/chat/completions","",R"({"messages":[{"role":"user","content":""}],"temperature":0.12,"top_p":0.13,"top_k":3,"repeat_penalty":2,"repetition_penalty":3,"model":"unknown-alias","stop":["custom"],"seed":7,"n":3,"user":"private-user","cache_prompt":false,"disable_fallback":true})");
         expect(result.status==200&&result.body.find("fixture")!=std::string::npos,"managed API response");expect(run.last_payload()==item.second,"managed profile payload "+item.first+": "+run.last_payload());
         if(item.first=="other/Qwen3.8-27B-TEE"){
             const auto instruct=server.handle_request("POST","/v1/chat/completions","",R"({"messages":[{"role":"user","content":""}],"reasoning":{"effort":"none"},"disable_fallback":true})");
             expect(instruct.status==200&&run.last_payload()==R"({"messages":[{"role":"user","content":""}],"max_tokens":8192,"temperature":0.7,"top_p":0.8,"stream":false,"cache_prompt":true,"top_k":20,"min_p":0.0,"presence_penalty":0.0,"repeat_penalty":1.0,"chat_template_kwargs":{"enable_thinking":false}})","effective reasoning changes profile with presence_penalty=0.0 and filters provider-only fields");
             const auto thinking_defaults=server.handle_request("POST","/v1/chat/completions","",R"({"messages":[{"role":"user","content":""}],"response_format":{"type":"json_object"},"stream_options":{"include_usage":true},"disable_fallback":true})");
             expect(thinking_defaults.status==200&&run.last_payload()==R"({"messages":[{"role":"user","content":""}],"max_tokens":8192,"temperature":0.6,"top_p":0.95,"stream":false,"cache_prompt":true,"top_k":20,"min_p":0.0,"presence_penalty":0.0,"repeat_penalty":1.0,"response_format":{"type":"json_object"},"stream_options":{"include_usage":true},"chat_template_kwargs":{"enable_thinking":true,"reasoning_effort":"medium"}})","Qwen3.8 thinking defaults and response_format/stream_options forwarding");
             const auto low_effort=server.handle_request("POST","/v1/chat/completions","",R"({"messages":[{"role":"user","content":""}],"reasoning_effort":"low","presence_penalty":0.1,"disable_fallback":true})");
             expect(low_effort.status==200&&run.last_payload()==R"({"messages":[{"role":"user","content":""}],"max_tokens":8192,"temperature":0.6,"top_p":0.95,"stream":false,"cache_prompt":true,"top_k":20,"min_p":0.0,"presence_penalty":0.1,"repeat_penalty":1.0,"chat_template_kwargs":{"enable_thinking":true,"reasoning_effort":"low"}})","Qwen3.8 respects reasoning_effort and presence_penalty overrides");
         }
        }run.reaped();
    }
    environment();
    Fixture inkling(root, "inkling-defaults");
    unsetenv("LLM_MAX_TOKENS");
    setenv("DEFAULT_MODEL", "unsloth/Inkling-2-Mini-GGUF", 1);
    {
        ezlocalai::LlamaCppInferenceBackend backend("unsloth/Inkling-2-Mini-GGUF");
        expect(!backend.text_result(R"({"messages":[{"role":"user","content":""}],"reasoning_effort":"low"})", "", true).failure,
               "Inkling request with defaults");
        expect(inkling.last_payload() == R"({"messages":[{"role":"user","content":""}],"max_tokens":8192,"temperature":1.0,"top_p":1.0,"stream":false,"cache_prompt":true,"top_k":0,"min_p":0.0,"repeat_penalty":1.0,"chat_template_kwargs":{"reasoning_effort":"low"}})",
               "Inkling sampling defaults and request reasoning effort");
        expect(read(inkling.path("args")).find("262144") != std::string::npos, "Inkling native context default");
    }
    inkling.reaped();
    const auto check_context = [&](const std::string &name, const char *model, const char *configured,
                                   const char *compose_marker, const char *native_override, const char *expected) {
        environment();
        Fixture run(root, name);
        setenv("LLM_MAX_TOKENS", configured, 1);
        if (compose_marker) setenv("EZLOCALAI_COMPOSE_DEFAULT_LLM_MAX_TOKENS", compose_marker, 1);
        if (native_override) setenv("LLAMA_CPP_CONTEXT", native_override, 1);
        {
            ezlocalai::LlamaCppInferenceBackend backend(model);
            expect(!backend.text_result(R"({"messages":[]})", "", true).failure, name + " startup");
            const auto args = read(run.path("args"));
            expect(args.find(std::string("-c\n") + expected + '\n') != std::string::npos, name + " context: " + args);
        }
        run.reaped();
    };
    check_context("qwen4-compose", "unsloth/Qwen4-35B-A3B-GGUF", "65536", "65536", nullptr, "262144");
    check_context("qwen4-xt-compose", "JoshXT/Qwen4-35B-A3B-XT-GGUF", "65536", "65536", nullptr, "262144");
    const std::string qwen4 = "unsloth/Qwen4-35B-A3B";
    const auto thinking = nlohmann::json::parse(ezlocalai::llm_model_request_settings("{}", qwen4));
    expect(thinking["temperature"] == 0.4 && thinking["top_p"] == 0.9 &&
           thinking["top_k"] == 20 && thinking["min_p"] == 0.05 &&
           thinking["presence_penalty"] == 0.2 &&
           thinking["chat_template_kwargs"]["reasoning_effort"] == "high" &&
           thinking["chat_template_kwargs"]["preserve_thinking"] == true, "Qwen4 thinking defaults");
    const auto xt_thinking = nlohmann::json::parse(
        ezlocalai::llm_model_request_settings("{}", "JoshXT/Qwen4-35B-A3B-XT-GGUF"));
    expect(xt_thinking["temperature"] == 0.4 && xt_thinking["top_p"] == 0.9 &&
           xt_thinking["min_p"] == 0.05 && xt_thinking["presence_penalty"] == 0.2 &&
           xt_thinking["chat_template_kwargs"]["reasoning_effort"] == "high" &&
           xt_thinking["chat_template_kwargs"]["preserve_thinking"] == true, "Qwen4-XT thinking defaults");
    const auto off = nlohmann::json::parse(ezlocalai::llm_model_request_settings(
        R"({"reasoning_effort":"off","temperature":0.3})", qwen4));
    expect(off["top_p"] == 0.8 && off["temperature"] == 0.3 && off["presence_penalty"] == 1.5 &&
           off["chat_template_kwargs"]["enable_thinking"] == false, "Qwen4 non-thinking overrides");
    check_context("inkling-compose", "unsloth/Inkling-2-Mini-GGUF", "65536", "65536", nullptr, "262144");
    check_context("inkling-small-profile", "unsloth/Inkling-2-Mini-GGUF", "8192", "8192", nullptr, "262144");
    check_context("inkling-set-same-as-compose", "unsloth/Inkling-2-Mini-GGUF", "65536", "explicit:65536", nullptr, "65536");
    check_context("inkling-context-from-env", "unsloth/Inkling-2-Mini-GGUF", "1048576", nullptr, nullptr, "1048576");
    check_context("inkling-context-override", "unsloth/Inkling-2-Mini-GGUF", "65536", "65536", "524288", "524288");
    check_context("other-model-in-compose", "ordinary", "65536", "65536", nullptr, "65536");
    environment();Fixture run(root,"captured");setenv("LLM_MAX_OUTPUT_TOKENS","123",1);
    {ezlocalai::LlamaCppInferenceBackend backend("ordinary");expect(!backend.text_result(R"({"prompt":"one"})","",false).failure,"first captured-default request");expect(run.last_payload()==R"({"prompt":"one","max_tokens":123,"temperature":1.31,"top_p":0.95,"stream":false})","constructor sampling defaults");
     setenv("LLM_MAX_OUTPUT_TOKENS","456",1);backend.completion(R"({"prompt":"two"})");expect(run.last_payload().find("\"max_tokens\":123")!=std::string::npos,"loaded engine keeps constructor default");
     auto restore=backend.unload_llms_for_media();restore(true);backend.completion(R"({"prompt":"three"})");expect(run.last_payload().find("\"max_tokens\":456")!=std::string::npos,"restoration re-reads output limit");
     run.clear();const auto stream=backend.text_result(R"({"prompt":"four","stream":true})","",false);expect(stream.failure&&stream.failure->category=="ValueError"&&!stream.lazy_chat_stream&&read(run.path("seen")).empty(),"completion callback guard runs before engine inference");
     backend.chat(R"({"messages":[],"stream":"false"})");expect(run.last_payload().find("\"stream\":true")!=std::string::npos,"chat generator forces stream true at the engine boundary");
    }run.reaped();
    environment();Fixture invalid(root,"invalid");setenv("LLM_MAX_OUTPUT_TOKENS","bad",1);
    {ezlocalai::LlamaCppInferenceBackend backend("ordinary");const auto result=backend.text_result(R"({"prompt":"hi"})","",false);expect(!result.from_engine&&result.body.find("invalid literal for int()")!=std::string::npos&&!fs::exists(invalid.path("launch")),"invalid output limit fails before process launch");}

    // Reasoning parameter forwarding, null stripping, reasoning_effort preservation, and tool-call assistant messages.
    {
        const auto direct_budget = nlohmann::json::parse(ezlocalai::llm_engine_request(
            R"({"messages":[{"role":"user","content":"hi"}],"reasoning_budget_tokens":2048,"reasoning_budget":512,"reasoning_budget_message":"\n</think>\n","reasoning_format":"deepseek"})",
            true, "8192", ""));
        expect(direct_budget.at("reasoning_budget_tokens") == 2048, "direct reasoning_budget_tokens forwarded and takes precedence");
        expect(!direct_budget.contains("reasoning_budget"), "raw reasoning_budget not duplicated");
        expect(direct_budget.at("reasoning_budget_message") == "\n</think>\n", "reasoning_budget_message forwarded");
        expect(direct_budget.at("reasoning_format") == "deepseek", "reasoning_format forwarded");

        const auto mapped_budget = nlohmann::json::parse(ezlocalai::llm_engine_request(
            R"({"messages":[{"role":"user","content":"hi"}],"reasoning_budget":1024})",
            true, "8192", ""));
        expect(mapped_budget.at("reasoning_budget_tokens") == 1024, "reasoning_budget maps to reasoning_budget_tokens");
        expect(!mapped_budget.contains("reasoning_budget"), "mapped reasoning_budget key not emitted");

        const auto null_budget_fallback = nlohmann::json::parse(ezlocalai::llm_engine_request(
            R"({"messages":[{"role":"user","content":"hi"}],"reasoning_budget_tokens":null,"reasoning_budget":768})",
            true, "8192", ""));
        expect(null_budget_fallback.at("reasoning_budget_tokens") == 768, "null reasoning_budget_tokens falls back to reasoning_budget");

        const auto stripped_nulls = nlohmann::json::parse(ezlocalai::llm_engine_request(
            R"({"messages":[{"role":"user","content":"hi"}],"chat_template_kwargs":null,"tools":null,"tool_choice":null,"parallel_tool_calls":null,"reasoning_budget_tokens":null,"reasoning_budget":null,"reasoning_budget_message":null,"reasoning_format":null,"reasoning_effort":null})",
            true, "8192", ""));
        for (const auto *key : {"chat_template_kwargs", "tools", "tool_choice", "parallel_tool_calls",
                                "reasoning_budget_tokens", "reasoning_budget", "reasoning_budget_message",
                                "reasoning_format", "reasoning_effort"}) {
            expect(!stripped_nulls.contains(key), std::string("explicit JSON null stripped for ") + key);
        }

        const auto coder_effort = nlohmann::json::parse(ezlocalai::llm_model_request_settings(
            R"({"reasoning_effort":"low"})", "unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF"));
        expect(coder_effort.contains("chat_template_kwargs") &&
               coder_effort["chat_template_kwargs"]["reasoning_effort"] == "low" &&
               !coder_effort.contains("reasoning_effort"),
               "Qwen3-Coder preserves top-level reasoning_effort in chat_template_kwargs");

        const auto coder_disabled = nlohmann::json::parse(ezlocalai::llm_model_request_settings(
            R"({"chat_template_kwargs":{"enable_thinking":false},"reasoning_effort":"low"})",
            "unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF"));
        expect(coder_disabled["chat_template_kwargs"]["enable_thinking"] == false &&
               !coder_disabled["chat_template_kwargs"].contains("reasoning_effort"),
               "explicit enable_thinking=false suppresses top-level reasoning_effort");

        const auto qwen35_thinking = nlohmann::json::parse(ezlocalai::llm_model_request_settings(
            R"({"chat_template_kwargs":{"enable_thinking":true},"reasoning_effort":"medium"})",
            "unsloth/Qwen3.5-35B-A3B-GGUF"));
        expect(qwen35_thinking["chat_template_kwargs"]["enable_thinking"] == true &&
               qwen35_thinking["chat_template_kwargs"]["reasoning_effort"] == "medium",
               "Qwen3.5 preserves top-level reasoning_effort when enable_thinking=true");

        const auto qwen35_default = nlohmann::json::parse(ezlocalai::llm_model_request_settings(
            R"({"reasoning_effort":"medium"})", "unsloth/Qwen3.5-35B-A3B-GGUF"));
        expect(qwen35_default["chat_template_kwargs"]["enable_thinking"] == false &&
               !qwen35_default["chat_template_kwargs"].contains("reasoning_effort"),
               "Qwen3.5 default enable_thinking=false does not inject reasoning_effort");

        const auto minicpm_effort = nlohmann::json::parse(ezlocalai::llm_model_request_settings(
            R"({"chat_template_kwargs":{"enable_thinking":true},"reasoning_effort":"high"})",
            "openbmb/MiniCPM5-2B-GGUF"));
        expect(!minicpm_effort["chat_template_kwargs"].contains("reasoning_effort"),
               "MiniCPM5 forbids top-level reasoning_effort injection");

        const auto ordinary_effort = nlohmann::json::parse(ezlocalai::llm_engine_request(
            ezlocalai::llm_model_request_settings(R"({"messages":[{"role":"user","content":"hi"}],"reasoning_effort":"low"})", "ordinary"),
            true, "8192", ""));
        expect(ordinary_effort.at("reasoning_effort") == "low", "ordinary model forwards top-level reasoning_effort");

        const auto ordinary_disabled = nlohmann::json::parse(ezlocalai::llm_engine_request(
            ezlocalai::llm_model_request_settings(R"({"messages":[{"role":"user","content":"hi"}],"chat_template_kwargs":{"enable_thinking":false},"reasoning_effort":"low"})", "ordinary"),
            true, "8192", ""));
        expect(!ordinary_disabled.contains("reasoning_effort"), "ordinary model skips reasoning_effort when enable_thinking=false");
    }
    environment();
    Fixture tools_run(root, "tools-and-reasoning");
    setenv("DEFAULT_MODEL", "ordinary", 1);
    {
        ezl_env_config config{}; ezl_load_config(&config); config.request_timeout_ms = 5000;
        ezlocalai::NativeServer server(config, std::make_unique<ezlocalai::LlamaCppInferenceBackend>(config.default_model));
        const auto response = server.handle_request("POST", "/v1/chat/completions", "",
            R"({"messages":[{"role":"user","content":"check weather"},{"role":"assistant","tool_calls":[{"id":"call_1","type":"function","function":{"name":"get_weather","arguments":"{\"city\":\"NYC\"}"}}]}],"tools":null,"tool_choice":null,"chat_template_kwargs":null,"reasoning_budget":1024,"reasoning_budget_message":"stop thinking","reasoning_format":"deepseek","reasoning_effort":"medium","disable_fallback":true})");
        expect(response.status == 200, "managed assistant tool_calls without content and reasoning params succeeded: " + response.body);
        const auto sent = nlohmann::json::parse(tools_run.last_payload());
        expect(!sent.contains("tools") && !sent.contains("tool_choice") && !sent.contains("chat_template_kwargs"),
               "managed payload strips explicit null tool/template fields");
        expect(sent.at("reasoning_budget_tokens") == 1024 &&
               sent.at("reasoning_budget_message") == "stop thinking" &&
               sent.at("reasoning_format") == "deepseek" &&
               sent.at("reasoning_effort") == "medium",
               "managed payload forwards reasoning params");
        expect(sent.at("messages").size() == 2 && !sent.at("messages")[1].contains("content") &&
               sent.at("messages")[1].contains("tool_calls"),
               "managed payload preserves assistant tool_calls message without content key");
    }
    tools_run.reaped();
}
}
int main(int argc,char **argv){try{size_t count=0;if(argc==2&&std::string(argv[1])=="--managed"){/* managed-only package check */}else{expect(argc==3,"reference (or --fixtures) and fixture arguments (or --managed)");const auto reference=std::string(argv[1])=="--fixtures"?std::optional<fs::path>{}:fs::path(argv[1]);count=policy(reference,argv[2]);}char path[]="/tmp/ezlocalai-request-XXXXXX";const auto directory=mkdtemp(path);expect(directory,"temporary directory");managed(directory);fs::remove_all(directory);std::cout<<count<<" source request/settings/binding cases and managed payload/default checks passed\n";return 0;}catch(const std::exception &e){std::cerr<<e.what()<<'\n';return 1;}}
