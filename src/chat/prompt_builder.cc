#include "mini_llama/chat/prompt_builder.h"

#include <cctype>
#include <map>
#include <string>
#include <vector>

#include "mini_llama/gguf/gguf.h"

namespace mini_llama {

namespace {

/**
 * 模板编译后的指令
 * kText   输出原文
 * kOutput 求值表达式并输出
 * kIf/kElif 条件成立则顺序执行 否则跳到 jump
 * kElse   无条件执行(走到这里说明前面所有分支都未命中)
 * kEndIf  空指令
 * kJmp    无条件跳到 jump(分支体结束 跳到 endif 之后)
 * kFor    开始循环 成立时顺序执行 否则跳到 jump(循环之后)
 * kEndFor 循环回边 jump 指向对应 kFor
 * kSet    定义局部变量
 */
struct Instr {
    enum Type { kText, kOutput, kIf, kElif, kElse, kEndIf, kJmp, kFor, kEndFor, kSet } type = kText;
    std::string text;       // kText: 原文; kOutput/kIf/kElif/kFor/kSet: 表达式
    std::string iter_var;   // kFor: 循环变量名
    size_t jump = 0;        // 跳转目标
};

/**
 * if 分支链的编译状态
 */
struct IfFrame {
    std::vector<size_t> pending;  // 待回填到"下一个分支"的分支头
    std::vector<size_t> exits;    // 待回填到"endif 之后"的 kJmp
};

struct ForFrame {
    size_t pc = 0;     // kFor 指令下标
    size_t index = 0;  // 当前迭代下标
};

/**
 * 模板求值时的变量环境
 */
struct EvalContext {
    const std::vector<ChatMessage>* messages = nullptr;
    const ChatMessage* current_message = nullptr;
    size_t message_index = 0;
    size_t loop_size = 0;
    bool add_generation_prompt = false;
    std::string loop_var;                      // 当前 for 的循环变量名
    std::map<std::string, std::string> locals;  // {% set %} 定义的变量
};

/**
 * 表达式求值的中间值
 * Jinja 的 undefined 语义用 kUndefined 表示: falsy 且输出空串
 */
struct Value {
    enum Kind { kUndefined, kStr, kBool, kInt, kMessages, kMessageVal, kLoop } kind = kUndefined;
    std::string str;
    bool b = false;
    long long integer = 0;
    const std::vector<ChatMessage>* messages = nullptr;
    const ChatMessage* message = nullptr;
    size_t loop_size = 0;

    static Value Undefined() { return Value(); }
    static Value Str(std::string s) {
        Value v;
        v.kind = kStr;
        v.str = std::move(s);
        return v;
    }
    static Value Bool(bool x) {
        Value v;
        v.kind = kBool;
        v.b = x;
        return v;
    }
    static Value Int(long long n) {
        Value v;
        v.kind = kInt;
        v.integer = n;
        return v;
    }
    static Value Messages(const std::vector<ChatMessage>* m) {
        Value v;
        v.kind = kMessages;
        v.messages = m;
        return v;
    }
    static Value Message(const ChatMessage* m) {
        Value v;
        v.kind = kMessageVal;
        v.message = m;
        return v;
    }
    static Value Loop(size_t index, size_t len) {
        Value v;
        v.kind = kLoop;
        v.integer = static_cast<long long>(index);
        v.loop_size = len;
        return v;
    }

    bool Truthy() const {
        switch (kind) {
        case kBool:
            return b;
        case kStr:
            return !str.empty();
        case kInt:
            return integer != 0;
        default:
            // undefined / 集合类型在 Jinja 中均为 falsy
            return false;
        }
    }

    long long AsInt() const {
        if (kind == kInt) {
            return integer;
        }
        if (kind == kStr && !str.empty()) {
            try {
                return std::stoll(str);
            } catch (const std::exception&) {
                return 0;
            }
        }
        if (kind == kBool) {
            return b ? 1 : 0;
        }
        return 0;
    }

    std::string ToText() const {
        switch (kind) {
        case kStr:
            return str;
        case kBool:
            return b ? "true" : "false";
        case kInt:
            return std::to_string(integer);
        default:
            return "";
        }
    }
};

static std::string Trim(const std::string& s) {
    size_t a = 0;
    while (a < s.size() && std::isspace(static_cast<unsigned char>(s[a]))) {
        ++a;
    }
    size_t b = s.size();
    while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) {
        --b;
    }
    return s.substr(a, b - a);
}

static std::string StripLeadingSpace(const std::string& s) {
    size_t a = 0;
    while (a < s.size() && std::isspace(static_cast<unsigned char>(s[a]))) {
        ++a;
    }
    return s.substr(a);
}

/**
 * 左裁剪: 剥掉紧邻标签之前的文本末尾空白
 * 注意: 这里只清空文本内容 不删除指令本身
 * 删除会让后续指令下标整体前移 而使已回填的跳转目标失效
 */
static void TrimLastText(std::vector<Instr>& instrs) {
    if (instrs.empty() || instrs.back().type != Instr::kText) {
        return;
    }
    std::string& text = instrs.back().text;
    while (!text.empty() && std::isspace(static_cast<unsigned char>(text.back()))) {
        text.pop_back();
    }
}

/**
 * 还原字符串字面量中的转义字符
 */
static std::string UnescapeString(const std::string& raw) {
    std::string out;
    out.reserve(raw.size());
    for (size_t i = 0; i < raw.size(); ++i) {
        if (raw[i] != '\\' || i + 1 >= raw.size()) {
            out += raw[i];
            continue;
        }
        char next = raw[++i];
        switch (next) {
        case 'n': out += '\n'; break;
        case 't': out += '\t'; break;
        case 'r': out += '\r'; break;
        case '\\': out += '\\'; break;
        case '\'': out += '\''; break;
        case '"': out += '"'; break;
        default:
            out += '\\';
            out += next;
            break;
        }
    }
    return out;
}

// ---------------------------------------------------------------------------
// 词法
// ---------------------------------------------------------------------------

enum class TokType { kEnd, kStr, kIdent, kNumber, kOp };

struct Token {
    TokType type = TokType::kEnd;
    std::string text;  // 字符串字面量已反转义
};

static std::vector<Token> Lex(const std::string& s) {
    static const char* kOps2[] = {"==", "!=", "<=", ">="};
    std::vector<Token> toks;
    size_t i = 0;
    while (i < s.size()) {
        unsigned char c = static_cast<unsigned char>(s[i]);
        if (std::isspace(c)) {
            ++i;
            continue;
        }
        if (c == '\'' || c == '"') {
            char quote = s[i++];
            std::string raw;
            while (i < s.size() && s[i] != quote) {
                if (s[i] == '\\' && i + 1 < s.size()) {
                    raw += s[i++];
                }
                raw += s[i++];
            }
            if (i < s.size()) {
                ++i;  // 跳过收尾引号
            }
            Token t;
            t.type = TokType::kStr;
            t.text = UnescapeString(raw);
            toks.push_back(t);
            continue;
        }
        if (std::isalpha(c) || c == '_') {
            size_t start = i;
            while (i < s.size() &&
                   (std::isalnum(static_cast<unsigned char>(s[i])) || s[i] == '_')) {
                ++i;
            }
            Token t;
            t.type = TokType::kIdent;
            t.text = s.substr(start, i - start);
            toks.push_back(t);
            continue;
        }
        if (std::isdigit(c)) {
            size_t start = i;
            while (i < s.size() && std::isdigit(static_cast<unsigned char>(s[i]))) {
                ++i;
            }
            Token t;
            t.type = TokType::kNumber;
            t.text = s.substr(start, i - start);
            toks.push_back(t);
            continue;
        }
        bool matched_two = false;
        if (i + 1 < s.size()) {
            std::string pair = s.substr(i, 2);
            for (const char* op : kOps2) {
                if (pair == op) {
                    matched_two = true;
                    break;
                }
            }
            if (matched_two) {
                Token t;
                t.type = TokType::kOp;
                t.text = pair;
                toks.push_back(t);
                i += 2;
                continue;
            }
        }
        Token t;
        t.type = TokType::kOp;
        t.text = std::string(1, s[i]);
        toks.push_back(t);
        ++i;
    }
    toks.push_back(Token());  // kEnd
    return toks;
}

/**
 * 按顶层 '|' 切分 跳过引号与括号内的 '|'
 */
static std::vector<std::string> SplitTopLevelPipes(const std::string& expr) {
    std::vector<std::string> parts;
    size_t start = 0;
    int depth = 0;
    char quote = '\0';
    for (size_t i = 0; i < expr.size(); ++i) {
        char c = expr[i];
        if (quote != '\0') {
            if (c == '\\') {
                ++i;
            } else if (c == quote) {
                quote = '\0';
            }
            continue;
        }
        if (c == '\'' || c == '"') {
            quote = c;
        } else if (c == '(' || c == '[') {
            ++depth;
        } else if (c == ')' || c == ']') {
            --depth;
        } else if (c == '|' && depth <= 0) {
            parts.push_back(expr.substr(start, i - start));
            start = i + 1;
        }
    }
    parts.push_back(expr.substr(start));
    return parts;
}

// ---------------------------------------------------------------------------
// 表达式求值
// ---------------------------------------------------------------------------

static Value ResolveAttr(const Value& base, const std::string& name) {
    if (base.kind == Value::kMessageVal) {
        const ChatMessage* msg = base.message;
        if (msg == nullptr) {
            return Value::Undefined();
        }
        if (name == "role") {
            return Value::Str(msg->role);
        }
        if (name == "content") {
            return Value::Str(msg->content);
        }
        // tool_calls / tool_call_id 等: 本实现内始终 undefined
        return Value::Undefined();
    }
    if (base.kind == Value::kLoop) {
        if (name == "index") {
            return Value::Int(base.integer + 1);
        }
        if (name == "index0") {
            return Value::Int(base.integer);
        }
        if (name == "first") {
            return Value::Bool(base.integer == 0);
        }
        if (name == "last") {
            return Value::Bool(base.integer + 1 >= static_cast<long long>(base.loop_size));
        }
        if (name == "length") {
            return Value::Int(static_cast<long long>(base.loop_size));
        }
        return Value::Undefined();
    }
    return Value::Undefined();
}

static Value ResolveIndex(const Value& base, const Value& index) {
    if (base.kind == Value::kMessages) {
        long long i = index.AsInt();
        if (base.messages == nullptr || i < 0 ||
            i >= static_cast<long long>(base.messages->size())) {
            return Value::Undefined();
        }
        return Value::Message(&(*base.messages)[static_cast<size_t>(i)]);
    }
    if (base.kind == Value::kMessageVal) {
        return ResolveAttr(base, index.ToText());
    }
    return Value::Undefined();
}

static Value ResolveIdent(EvalContext& ctx, const std::string& name) {
    auto it = ctx.locals.find(name);
    if (it != ctx.locals.end()) {
        return Value::Str(it->second);
    }
    if (name == "add_generation_prompt") {
        return Value::Bool(ctx.add_generation_prompt);
    }
    if (name == "messages") {
        return Value::Messages(ctx.messages);
    }
    if (!ctx.loop_var.empty() && name == ctx.loop_var) {
        return Value::Message(ctx.current_message);
    }
    if (name == "message") {
        return Value::Message(ctx.current_message);
    }
    if (name == "loop") {
        return Value::Loop(ctx.message_index, ctx.loop_size);
    }
    // tools / tool_call / namespace(...) 等未定义变量
    return Value::Undefined();
}

/**
 * 递归下降求值 优先级 or < and < not < 比较 < 加减 < 主表达式
 * 括号由主表达式里的 '(' ... ')' 自然处理
 */
class ExprParser {
public:
    ExprParser(const std::vector<Token>& toks, EvalContext& ctx)
        : toks_(toks), ctx_(ctx) {}

    Value ParseExpression() {
        Value value = ParseOr();
        // 未识别的尾部(如 `is defined`) 直接丢弃
        while (!AtEnd()) {
            ++pos_;
        }
        return value;
    }

private:
    const Token& Peek() const { return toks_[pos_]; }
    bool AtEnd() const { return Peek().type == TokType::kEnd; }
    std::string PeekOp() const {
        return Peek().type == TokType::kOp ? Peek().text : std::string();
    }
    bool MatchIdent(const char* name) {
        if (Peek().type == TokType::kIdent && Peek().text == name) {
            ++pos_;
            return true;
        }
        return false;
    }

    Value ParseOr() {
        Value value = ParseAnd();
        while (MatchIdent("or")) {
            Value right = ParseAnd();
            value = Value::Bool(value.Truthy() || right.Truthy());
        }
        return value;
    }

    Value ParseAnd() {
        Value value = ParseNot();
        while (MatchIdent("and")) {
            Value right = ParseNot();
            value = Value::Bool(value.Truthy() && right.Truthy());
        }
        return value;
    }

    Value ParseNot() {
        if (MatchIdent("not")) {
            return Value::Bool(!ParseNot().Truthy());
        }
        return ParseComparison();
    }

    Value ParseComparison() {
        Value value = ParseAdditive();
        while (true) {
            std::string op = PeekOp();
            if (op != "==" && op != "!=" && op != "<" && op != ">" && op != "<=" &&
                op != ">=") {
                break;
            }
            ++pos_;
            Value right = ParseAdditive();
            if (op == "==") {
                value = Value::Bool(value.ToText() == right.ToText());
            } else if (op == "!=") {
                value = Value::Bool(value.ToText() != right.ToText());
            } else if (op == "<") {
                value = Value::Bool(value.AsInt() < right.AsInt());
            } else if (op == ">") {
                value = Value::Bool(value.AsInt() > right.AsInt());
            } else if (op == "<=") {
                value = Value::Bool(value.AsInt() <= right.AsInt());
            } else {
                value = Value::Bool(value.AsInt() >= right.AsInt());
            }
        }
        return value;
    }

    Value ParseAdditive() {
        Value value = ParsePrimary();
        while (true) {
            std::string op = PeekOp();
            if (op == "+") {
                ++pos_;
                // 模板里 '+' 全部是字符串拼接
                value = Value::Str(value.ToText() + ParsePrimary().ToText());
            } else if (op == "-") {
                ++pos_;
                value = Value::Int(value.AsInt() - ParsePrimary().AsInt());
            } else {
                break;
            }
        }
        return value;
    }

    Value ParsePrimary() {
        Value value = ParseAtom();
        while (true) {
            if (PeekOp() == ".") {
                ++pos_;
                if (Peek().type == TokType::kIdent) {
                    std::string name = Peek().text;
                    ++pos_;
                    value = ResolveAttr(value, name);
                } else {
                    value = Value::Undefined();
                }
            } else if (PeekOp() == "[") {
                ++pos_;
                Value index = ParseOr();
                if (PeekOp() == "]") {
                    ++pos_;
                }
                value = ResolveIndex(value, index);
            } else {
                break;
            }
        }
        return value;
    }

    Value ParseAtom() {
        const Token& tok = Peek();
        if (tok.type == TokType::kStr) {
            ++pos_;
            return Value::Str(tok.text);
        }
        if (tok.type == TokType::kNumber) {
            ++pos_;
            return Value::Int(std::stoll(tok.text));
        }
        if (tok.type == TokType::kIdent) {
            if (tok.text == "true" || tok.text == "True") {
                ++pos_;
                return Value::Bool(true);
            }
            if (tok.text == "false" || tok.text == "False") {
                ++pos_;
                return Value::Bool(false);
            }
            if (tok.text == "none" || tok.text == "None") {
                ++pos_;
                return Value::Undefined();
            }
            std::string name = tok.text;
            ++pos_;
            return ResolveIdent(ctx_, name);
        }
        if (tok.type == TokType::kOp && tok.text == "(") {
            ++pos_;
            Value inner = ParseOr();
            if (PeekOp() == ")") {
                ++pos_;
            }
            return inner;
        }
        if (tok.type == TokType::kOp && tok.text == "[") {
            // 列表字面量 本实现内不支持元素存取
            ++pos_;
            int depth = 1;
            while (!AtEnd() && depth > 0) {
                if (PeekOp() == "[") {
                    ++depth;
                } else if (PeekOp() == "]") {
                    --depth;
                }
                ++pos_;
            }
            return Value::Undefined();
        }
        if (!AtEnd()) {
            ++pos_;
        }
        return Value::Undefined();
    }

    const std::vector<Token>& toks_;
    EvalContext& ctx_;
    size_t pos_ = 0;
};

/**
 * 极简 tojson: 仅保证字符串形态可读 模板的 tools 分支在本实现内是死路径
 */
static std::string ToJson(const Value& value) {
    if (value.kind != Value::kStr) {
        return value.ToText();
    }
    std::string out = "\"";
    for (char c : value.str) {
        switch (c) {
        case '"': out += "\\\""; break;
        case '\\': out += "\\\\"; break;
        case '\n': out += "\\n"; break;
        case '\t': out += "\\t"; break;
        case '\r': out += "\\r"; break;
        default: out += c; break;
        }
    }
    out += "\"";
    return out;
}

static Value ApplyFilter(const std::string& filter, const Value& value) {
    std::string name = filter;
    size_t paren = name.find('(');
    if (paren != std::string::npos) {
        name = name.substr(0, paren);
    }
    name = Trim(name);
    if (name == "tojson") {
        return Value::Str(ToJson(value));
    }
    // 未知过滤器透传原值 避免产出垃圾
    return value;
}

static Value EvalExprValue(const std::string& expr_raw, EvalContext& ctx) {
    std::string expr = Trim(expr_raw);
    if (expr.empty()) {
        return Value::Undefined();
    }
    std::vector<std::string> segments = SplitTopLevelPipes(expr);
    std::vector<Token> tokens = Lex(segments[0]);
    EvalContext local = ctx;
    ExprParser parser(tokens, local);
    Value value = parser.ParseExpression();
    for (size_t i = 1; i < segments.size(); ++i) {
        value = ApplyFilter(segments[i], value);
    }
    return value;
}

static std::string EvalExpr(const std::string& expr_raw, EvalContext& ctx) {
    return EvalExprValue(expr_raw, ctx).ToText();
}

static bool EvalCondition(const std::string& cond_raw, EvalContext& ctx) {
    return EvalExprValue(cond_raw, ctx).Truthy();
}

// ---------------------------------------------------------------------------
// 模板编译
// ---------------------------------------------------------------------------

static std::vector<Instr> CompileTemplate(const std::string& tmpl_src) {
    std::vector<Instr> instrs;
    std::vector<IfFrame> if_stack;
    std::vector<ForFrame> for_stack;
    size_t pos = 0;
    bool trim_next_leading = false;

    // 对齐 Jinja2 默认的 keep_trailing_newline=False: 丢弃源模板末尾的一个换行
    std::string tmpl = tmpl_src;
    if (!tmpl.empty() && tmpl.back() == '\n') {
        tmpl.pop_back();
    }

    while (pos < tmpl.size()) {
        if (pos + 1 < tmpl.size() && tmpl[pos] == '{' && tmpl[pos + 1] == '%') {
            size_t p = pos + 2;
            bool trim_left = (p < tmpl.size() && tmpl[p] == '-');
            if (trim_left) {
                ++p;
            }
            size_t end = tmpl.find("%}", p);
            if (end == std::string::npos) {
                break;
            }
            bool trim_right = (end > p && tmpl[end - 1] == '-');
            std::string stmt = Trim(tmpl.substr(p, end - p - (trim_right ? 1 : 0)));
            pos = end + 2;
            if (trim_left) {
                TrimLastText(instrs);
            }
            trim_next_leading = trim_right;

            if (stmt.rfind("for ", 0) == 0) {
                // {% for message in messages %}
                std::string rest = Trim(stmt.substr(4));
                size_t in_pos = rest.find(" in ");
                Instr instr;
                instr.type = Instr::kFor;
                if (in_pos != std::string::npos) {
                    instr.iter_var = Trim(rest.substr(0, in_pos));
                    instr.text = Trim(rest.substr(in_pos + 4));
                } else {
                    instr.iter_var = rest;
                }
                instrs.push_back(instr);
                ForFrame frame;
                frame.pc = instrs.size() - 1;
                for_stack.push_back(frame);
            } else if (stmt == "endfor") {
                if (for_stack.empty()) {
                    continue;
                }
                ForFrame frame = for_stack.back();
                for_stack.pop_back();
                Instr instr;
                instr.type = Instr::kEndFor;
                instr.jump = frame.pc;
                instrs.push_back(instr);
                // kFor 在迭代结束或不可迭代时跳到 for 之后
                instrs[frame.pc].jump = instrs.size();
            } else if (stmt.rfind("if ", 0) == 0) {
                Instr instr;
                instr.type = Instr::kIf;
                instr.text = Trim(stmt.substr(3));
                instrs.push_back(instr);
                IfFrame frame;
                frame.pending.push_back(instrs.size() - 1);
                if_stack.push_back(frame);
            } else if (stmt.rfind("elif ", 0) == 0) {
                if (if_stack.empty()) {
                    continue;
                }
                IfFrame& frame = if_stack.back();
                Instr jmp;
                jmp.type = Instr::kJmp;
                instrs.push_back(jmp);
                frame.exits.push_back(instrs.size() - 1);

                Instr instr;
                instr.type = Instr::kElif;
                instr.text = Trim(stmt.substr(5));
                instrs.push_back(instr);
                size_t idx = instrs.size() - 1;
                for (size_t pidx : frame.pending) {
                    instrs[pidx].jump = idx;
                }
                frame.pending.assign(1, idx);
            } else if (stmt == "else") {
                if (if_stack.empty()) {
                    continue;
                }
                IfFrame& frame = if_stack.back();
                Instr jmp;
                jmp.type = Instr::kJmp;
                instrs.push_back(jmp);
                frame.exits.push_back(instrs.size() - 1);

                Instr instr;
                instr.type = Instr::kElse;
                instrs.push_back(instr);
                size_t idx = instrs.size() - 1;
                for (size_t pidx : frame.pending) {
                    instrs[pidx].jump = idx;
                }
                frame.pending.assign(1, idx);
            } else if (stmt == "endif") {
                if (if_stack.empty()) {
                    continue;
                }
                IfFrame frame = if_stack.back();
                if_stack.pop_back();
                Instr instr;
                instr.type = Instr::kEndIf;
                instrs.push_back(instr);
                size_t after = instrs.size();
                for (size_t pidx : frame.pending) {
                    instrs[pidx].jump = after;
                }
                for (size_t idx : frame.exits) {
                    instrs[idx].jump = after;
                }
            } else if (stmt.rfind("set ", 0) == 0) {
                Instr instr;
                instr.type = Instr::kSet;
                instr.text = Trim(stmt.substr(4));
                instrs.push_back(instr);
            }
            // 其余语句(如 break/continue)忽略
        } else if (pos + 1 < tmpl.size() && tmpl[pos] == '{' &&
                   tmpl[pos + 1] == '{') {
            size_t p = pos + 2;
            bool trim_left = (p < tmpl.size() && tmpl[p] == '-');
            if (trim_left) {
                ++p;
            }
            size_t end = tmpl.find("}}", p);
            if (end == std::string::npos) {
                break;
            }
            bool trim_right = (end > p && tmpl[end - 1] == '-');
            std::string expr = Trim(tmpl.substr(p, end - p - (trim_right ? 1 : 0)));
            pos = end + 2;
            if (trim_left) {
                TrimLastText(instrs);
            }
            trim_next_leading = trim_right;
            Instr instr;
            instr.type = Instr::kOutput;
            instr.text = expr;
            instrs.push_back(instr);
        } else {
            size_t end = pos;
            while (end < tmpl.size() &&
                   !(tmpl[end] == '{' && end + 1 < tmpl.size() &&
                     (tmpl[end + 1] == '%' || tmpl[end + 1] == '{'))) {
                ++end;
            }
            std::string text = tmpl.substr(pos, end - pos);
            pos = end;
            if (trim_next_leading) {
                text = StripLeadingSpace(text);
                trim_next_leading = false;
            }
            if (!text.empty()) {
                Instr instr;
                instr.type = Instr::kText;
                instr.text = text;
                instrs.push_back(instr);
            }
        }
    }

    // 未闭合的 if: 分支头与分支尾都跳到末尾
    while (!if_stack.empty()) {
        IfFrame& frame = if_stack.back();
        for (size_t pidx : frame.pending) {
            instrs[pidx].jump = instrs.size();
        }
        for (size_t idx : frame.exits) {
            instrs[idx].jump = instrs.size();
        }
        if_stack.pop_back();
    }
    while (!for_stack.empty()) {
        instrs[for_stack.back().pc].jump = instrs.size();
        for_stack.pop_back();
    }

    return instrs;
}

/**
 * 执行编译后的指令
 */
static std::string ExecuteTemplate(const std::vector<Instr>& instrs,
                                   const std::vector<ChatMessage>& messages,
                                   bool add_gen) {
    std::string output;
    EvalContext ctx;
    ctx.messages = &messages;
    ctx.add_generation_prompt = add_gen;
    ctx.loop_size = messages.size();

    std::map<size_t, size_t> for_state;  // kFor 下标 -> 当前迭代下标
    size_t pc = 0;

    while (pc < instrs.size()) {
        const Instr& instr = instrs[pc];
        switch (instr.type) {
        case Instr::kText:
            output += instr.text;
            ++pc;
            break;
        case Instr::kOutput:
            output += EvalExpr(instr.text, ctx);
            ++pc;
            break;
        case Instr::kIf:
        case Instr::kElif:
            if (EvalCondition(instr.text, ctx)) {
                ++pc;
            } else {
                pc = instr.jump;  // 跳到下一个分支头或 endif 之后
            }
            break;
        case Instr::kElse:
            // 能走到这里说明前面分支都未命中
            ++pc;
            break;
        case Instr::kEndIf:
            ++pc;
            break;
        case Instr::kJmp:
            pc = instr.jump;
            break;
        case Instr::kSet: {
            size_t eq = instr.text.find('=');
            if (eq != std::string::npos) {
                std::string name = Trim(instr.text.substr(0, eq));
                ctx.locals[name] = EvalExpr(instr.text.substr(eq + 1), ctx);
            }
            ++pc;
            break;
        }
        case Instr::kFor: {
            // 仅支持对 messages 迭代 tools/tool_calls 等未定义集合直接跳过
            if (instr.text != "messages" || messages.empty()) {
                pc = instr.jump;
                break;
            }
            for_state[pc] = 0;
            ctx.loop_var = instr.iter_var;
            ctx.loop_size = messages.size();
            ctx.message_index = 0;
            ctx.current_message = &messages[0];
            ++pc;
            break;
        }
        case Instr::kEndFor: {
            auto it = for_state.find(instr.jump);
            if (it == for_state.end()) {
                ++pc;
                break;
            }
            ++it->second;
            if (it->second >= messages.size()) {
                for_state.erase(it);
                ctx.loop_var.clear();
                ctx.message_index = 0;
                ctx.current_message = nullptr;
                ++pc;
            } else {
                ctx.message_index = it->second;
                ctx.current_message = &messages[it->second];
                pc = instr.jump + 1;  // 回到循环体开头
            }
            break;
        }
        }
    }

    return output;
}

}  // namespace

void PromptBuilder::SetChatTemplate(const std::string& template_str) {
    chat_template_ = template_str;
}

std::string PromptBuilder::Build(const std::vector<ChatMessage>& messages) const {
    if (chat_template_.empty()) {
        return BuildPlain(messages);
    }

    // gguf模型内一般直接存储了Jinja2语法的模板字符串(tokenizer.chat_template)
    if (chat_template_.size() >= 2 && chat_template_[0] == '{' &&
        (chat_template_[1] == '%' || chat_template_[1] == '{')) {
        // 模板字符串编译为指令
        auto instrs = CompileTemplate(chat_template_);
        // 执行指令生成文本
        return ExecuteTemplate(instrs, messages, true);
    }

    if (chat_template_ == "qwen2") {
        return BuildQwen2(messages);
    }

    return BuildPlain(messages);
}

std::string PromptBuilder::BuildPlain(const std::vector<ChatMessage>& messages) const {
    std::string prompt;
    for (const auto& msg : messages) {
        if (msg.role == "system") {
            prompt += "System: " + msg.content + "\n";
        } else if (msg.role == "user") {
            prompt += "User: " + msg.content + "\n";
        } else if (msg.role == "assistant") {
            prompt += "Assistant: " + msg.content + "\n";
        }
    }
    prompt += "Assistant:";
    return prompt;
}

std::string PromptBuilder::BuildQwen2(const std::vector<ChatMessage>& messages) const {
    std::string prompt;
    bool has_system = false;
    for (const auto& msg : messages) {
        if (msg.role == "system") {
            has_system = true;
            break;
        }
    }

    if (!has_system) {
        prompt += "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n";
    }

    for (const auto& msg : messages) {
        if (msg.role != "system" && msg.role != "user" && msg.role != "assistant") {
            continue;
        }
        prompt += "<|im_start|>" + msg.role + "\n" + msg.content + "<|im_end|>\n";
    }

    prompt += "<|im_start|>assistant\n";
    return prompt;
}

std::string LoadChatTemplateFromGguf(const std::string& gguf_path, std::string& error) {
    error.clear();
    GgufReader reader;
    if (!reader.Open(gguf_path, error)) {
        return "";
    }
    return LoadChatTemplateFromGguf(reader);
}

std::string LoadChatTemplateFromGguf(const GgufReader& reader) {
    std::string result;
    
    auto get_string = [&reader](const std::string& key) -> const std::string* {
        const GgufMetadataKV* kv = reader.GetMetadataByKey(key);
        if (kv == nullptr || kv->value.value_type != GgufMetadataValueType::kgguf_string) {
            return nullptr;
        }
        return &kv->value.string;
    };

    // 优先使用模型自带的 chat template
    if (const std::string* tmpl = get_string("tokenizer.chat_template")) {
        result = *tmpl;
        return result;
    }

    // 回退：根据基本架构返回内置模板名
    if (const std::string* arch = get_string("general.architecture")) {
        if (*arch == "qwen2") {
            return "qwen2";
        }
    }
    return result;
}

}  // namespace mini_llama
