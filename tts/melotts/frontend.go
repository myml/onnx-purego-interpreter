package melotts

import (
	"bufio"
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"strings"

	"golang.org/x/text/unicode/norm"
)

// Sentence 是一句文本经过完整前端后得到的 token/tone 序列。
// Phones/Tones 为加 blank 之前的值；X/XTones 为模型输入（MeloTTS add_blank=1 时
// 长度为 2*len(Phones)+1，交替插入 0）。
type Sentence struct {
	Text   string
	Phones []int64
	Tones  []int64
	X      []int64
	XTones []int64
}

// Frontend 是 MeloTTS 的纯 Go 文本前端：NFC、规则 FST、标点规范化、切词、短语匹配、
// lexicon 发音查询、切句与 AddBlank。加载后只读，可并发 Tokenize。
type Frontend struct {
	lex      *lexicon
	rules    []*openFST
	addBlank bool
}

// lexiconEntry 是一个词条对应的音素 token 与 tone。
type lexiconEntry struct {
	tokens []int64
	tones  []int64
}

// lexicon 保存 lexicon、tokens 映射与短语匹配用的词集合。
type lexicon struct {
	words     map[string]lexiconEntry
	allWords  map[string]struct{}
	tokenToID map[string]int32
	idToToken map[int32]string // 仅用于调试/错误信息，可为空
}

// NewFrontend 只加载文本前端（tokens/lexicon/规则 FST），不加载 ONNX 模型，
// 适合做前端单元测试或在没有模型时做文本规范化。
func NewFrontend(modelDir string, opts ...Option) (*Frontend, error) {
	if modelDir == "" {
		return nil, fmt.Errorf("melotts: modelDir is empty")
	}
	cfg := defaultConfig()
	for _, opt := range opts {
		if opt != nil {
			opt(&cfg)
		}
	}
	lex, err := loadLexicon(resolvePath(modelDir, cfg.lexiconFile), resolvePath(modelDir, cfg.tokensFile))
	if err != nil {
		return nil, err
	}
	rules := make([]*openFST, 0, len(cfg.ruleFSTs))
	for _, name := range cfg.ruleFSTs {
		f, err := loadOpenFST(resolvePath(modelDir, name))
		if err != nil {
			return nil, err
		}
		rules = append(rules, f)
	}
	// MeloTTS 模型 add_blank=1；New 会根据模型 metadata 覆盖该值。默认打开，
	// 使 NewFrontend 的 X/XTones 直接与 sherpa 的模型输入一致。
	return &Frontend{lex: lex, rules: rules, addBlank: true}, nil
}

// resolvePath 将相对路径解析到 modelDir 下，绝对路径保持不变。
func resolvePath(modelDir, path string) string {
	if filepath.IsAbs(path) {
		return path
	}
	return filepath.Join(modelDir, path)
}

// DefaultRuleFSTs 返回与 N150 MeloTTS 服务一致的规则文件顺序副本。
func DefaultRuleFSTs() []string {
	return []string{"date.fst", "number.fst", "phone.fst", "new_heteronym.fst"}
}

// NormalizeText 执行 NFC 与规则 FST 链（默认 date、number、phone、new_heteronym）。
// 返回的是小写化/切词之前的文本，对应 sherpa-onnx 的 NormalizeText。
func (f *Frontend) NormalizeText(text string) string {
	s := norm.NFC.String(text)
	for _, r := range f.rules {
		s = r.normalize(s)
	}
	return s
}

// Tokenize 将输入文本转为句子与模型 token/tone 序列。
// 空文本、全 OOV 文本或规则后为空时返回 nil（不返回 error，和 sherpa 的
// “Failed to convert ...”行为对应：上层应视为没有可合成文本）。
func (f *Frontend) Tokenize(text string) ([]Sentence, error) {
	if f == nil || f.lex == nil {
		return nil, fmt.Errorf("melotts: nil frontend")
	}
	normalized := f.NormalizeText(text)
	// C++ ToLowerCase 使用 Unicode simple lower；Go strings.ToLower 同样是简单映射。
	s := strings.ToLower(normalized)
	// 以下替换顺序与 MeloTtsLexicon::ConvertTextToTokenIds 一致。
	s = strings.NewReplacer("：", ",", "、", ",", "；", ",", "。", ".", "？", "?", "！", "!").Replace(s)
	words := splitAndMergeWords(s)
	phrases := phraseMatch(words, f.lex.allWords)

	var out []Sentence
	var curTokens, curTones []int64
	var curText strings.Builder
	flush := func() {
		if len(curTokens) == 0 {
			return
		}
		phones := append([]int64(nil), curTokens...)
		tones := append([]int64(nil), curTones...)
		x := phones
		xt := tones
		if f.addBlank {
			x = addBlank(phones)
			xt = addBlank(tones)
		}
		out = append(out, Sentence{Text: curText.String(), Phones: phones, Tones: tones, X: x, XTones: xt})
		curTokens = nil
		curTones = nil
		curText.Reset()
	}
	for _, w := range phrases {
		ids := f.lex.convertWordToIDs(w)
		if len(ids.tokens) == 0 {
			// OOV 静默丢弃（与 sherpa 一致）；不结束当前句子。
			continue
		}
		curTokens = append(curTokens, ids.tokens...)
		curTones = append(curTones, ids.tones...)
		curText.WriteString(w)
		if isSentenceEndPunct(w) {
			flush()
		}
	}
	flush()
	return out, nil
}

// addBlank 在 token 之间与首尾插入 0（blank），与 sherpa Onnx 的 AddBlank 一致。
func addBlank(x []int64) []int64 {
	out := make([]int64, len(x)*2+1)
	for i, v := range x {
		out[2*i+1] = v
	}
	return out
}

// isSentenceEndPunct 对应 MeloTtsLexicon 的切句标点集合。
func isSentenceEndPunct(w string) bool {
	switch w {
	case ".", "!", "?", ",", "。", "！", "？", "，":
		return true
	default:
		return false
	}
}

// readTokens 读取 sherpa tokens.txt（每行 "token id"），并做 MeloTTS 的标点别名。
func readTokens(path string) (map[string]int32, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, fmt.Errorf("melotts tokens: %w", err)
	}
	defer f.Close()
	m := make(map[string]int32)
	sc := bufio.NewScanner(f)
	sc.Buffer(make([]byte, 0, 64*1024), 1024*1024)
	line := 0
	for sc.Scan() {
		line++
		fields := strings.Fields(sc.Text())
		if len(fields) == 0 {
			continue
		}
		if len(fields) != 2 {
			return nil, fmt.Errorf("melotts tokens: line %d: expected 2 fields, got %d", line, len(fields))
		}
		id, err := strconv.ParseInt(fields[1], 10, 32)
		if err != nil {
			return nil, fmt.Errorf("melotts tokens: line %d: invalid id: %w", line, err)
		}
		m[fields[0]] = int32(id)
	}
	if err := sc.Err(); err != nil {
		return nil, fmt.Errorf("melotts tokens: %w", err)
	}
	if id, ok := m["_"]; ok {
		m[" "] = id
	}
	aliases := [][2]string{{",", "，"}, {".", "。"}, {"!", "！"}, {"?", "？"}}
	for _, p := range aliases {
		_, hasASCII := m[p[0]]
		_, hasFull := m[p[1]]
		if hasASCII && !hasFull {
			m[p[1]] = m[p[0]]
		}
		if !hasASCII && hasFull {
			m[p[0]] = m[p[1]]
		}
	}
	if _, ok := m["、"]; !ok {
		if id, ok := m["，"]; ok {
			m["、"] = id
		}
	}
	return m, nil
}

// loadLexicon 读取 lexicon.txt 与 tokens.txt。
func loadLexicon(lexiconPath, tokensPath string) (*lexicon, error) {
	tokens, err := readTokens(tokensPath)
	if err != nil {
		return nil, err
	}
	f, err := os.Open(lexiconPath)
	if err != nil {
		return nil, fmt.Errorf("melotts lexicon: %w", err)
	}
	defer f.Close()
	l := &lexicon{
		words:     make(map[string]lexiconEntry),
		allWords:  make(map[string]struct{}),
		tokenToID: tokens,
	}
	sc := bufio.NewScanner(f)
	sc.Buffer(make([]byte, 0, 64*1024), 1024*1024)
	line := 0
	for sc.Scan() {
		line++
		fields := strings.Fields(sc.Text())
		if len(fields) == 0 {
			continue
		}
		word := asciiLower(fields[0])
		if _, exists := l.words[word]; exists {
			continue // C++: Duplicated word; ignore it.
		}
		rest := fields[1:]
		if len(rest)%2 != 0 {
			return nil, fmt.Errorf("melotts lexicon: line %d: odd number of phone/tone fields", line)
		}
		n := len(rest) / 2
		phones := rest[:n]
		tones := rest[n:]
		ids := make([]int64, 0, n)
		tns := make([]int64, 0, n)
		ok := true
		for i := 0; i < n; i++ {
			tid, found := tokens[phones[i]]
			if !found {
				ok = false
				break
			}
			tv, err := strconv.ParseInt(tones[i], 10, 64)
			if err != nil {
				return nil, fmt.Errorf("melotts lexicon: line %d: invalid tone %q: %w", line, tones[i], err)
			}
			if tv < 0 || tv > 50 {
				return nil, fmt.Errorf("melotts lexicon: line %d: tone %d out of range [0,50]", line, tv)
			}
			ids = append(ids, int64(tid))
			tns = append(tns, tv)
		}
		if !ok || len(ids) == 0 {
			continue // C++: ConvertTokensToIds returns empty -> continue.
		}
		l.words[word] = lexiconEntry{tokens: ids, tones: tns}
	}
	if err := sc.Err(); err != nil {
		return nil, fmt.Errorf("melotts lexicon: %w", err)
	}
	// 中文+英文 MeloTTS 的硬编码别名；operator[] 缺键时插入空条目，这里同样处理。
	if e, ok := l.words["母"]; ok {
		l.words["呣"] = e
	} else {
		l.words["呣"] = lexiconEntry{}
	}
	if e, ok := l.words["恩"]; ok {
		l.words["嗯"] = e
	} else {
		l.words["嗯"] = lexiconEntry{}
	}
	for w := range l.words {
		l.allWords[w] = struct{}{}
	}
	return l, nil
}

// convertWordToIDs 对应 MeloTtsLexicon::ConvertWordToIds。
// 顺序：整词 lexicon → token（标点/符号，tone=0）→ SplitUtf8 后逐词/逐字节回退。
func (l *lexicon) convertWordToIDs(w string) lexiconEntry {
	if e, ok := l.words[w]; ok {
		return lexiconEntry{tokens: append([]int64(nil), e.tokens...), tones: append([]int64(nil), e.tones...)}
	}
	if id, ok := l.tokenToID[w]; ok {
		return lexiconEntry{tokens: []int64{int64(id)}, tones: []int64{0}}
	}
	var ans lexiconEntry
	words := splitAndMergeWords(w)
	for _, word := range words {
		if _, ok := l.words[word]; ok {
			ids := l.convertWordToIDs(word)
			ans.tokens = append(ans.tokens, ids.tokens...)
			ans.tones = append(ans.tones, ids.tones...)
			continue
		}
		// C++: for (char c : word) { s = c; if lexicon contains s ... }
		// 这里按字节回退（对 ASCII 单字符词条有效；对多字节字符基本不命中）。
		for i := 0; i < len(word); i++ {
			s := word[i : i+1]
			if e, ok := l.words[s]; ok {
				ans.tokens = append(ans.tokens, e.tokens...)
				ans.tones = append(ans.tones, e.tones...)
			}
		}
	}
	return ans
}

// asciiLower 只对 ASCII A-Z 做小写，用于 lexicon 词条的 C++ 字节级小写。
func asciiLower(s string) string {
	b := []byte(s)
	for i, c := range b {
		if c >= 'A' && c <= 'Z' {
			b[i] = c + ('a' - 'A')
		}
	}
	return string(b)
}

// isASCIIAlpha / isASCIIPunct / isASCIISpace 与 C locale 的 isalpha/ispunct/isspace 对应。
func isASCIIAlpha(c byte) bool {
	return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z')
}

func isASCIIPunct(c byte) bool {
	return (c >= 0x21 && c <= 0x2f) || (c >= 0x3a && c <= 0x40) ||
		(c >= 0x5b && c <= 0x60) || (c >= 0x7b && c <= 0x7e)
}

func isASCIISpace(c byte) bool {
	switch c {
	case ' ', '\t', '\n', '\v', '\f', '\r':
		return true
	}
	return false
}

// isAlphaOrPunctByte 对应 sherpa 的 IsAlphaOrPunct(int ch)（C locale，只认 ASCII）。
func isAlphaOrPunctByte(c byte) bool { return isASCIIAlpha(c) || isASCIIPunct(c) }

// isPunctForMerge 对应 text-utils.cc 的静态 IsPunct(char c)：ASCII 标点但排除单引号。
func isPunctForMerge(c byte) bool { return c != '\'' && isASCIIPunct(c) }

// isSpecialWord 对应 text-utils.cc 的 IsSpecial：德语/西班牙语/法语变音字符与法语 ’。
func isSpecialWord(w string) bool {
	if len(w) == 3 && w[0] == 0xe2 && w[1] == 0x80 && w[2] == 0x99 {
		return true
	}
	if len(w) != 2 || w[0] != 0xc3 {
		return false
	}
	switch w[1] {
	case 0xa4, 0xb6, 0xbc, 0x84, 0x96, 0x9c, 0x9f, // 德语
		0xa1, 0xa9, 0xad, 0xb3, 0xba, 0xb1, 0x81, 0x89, 0x8d, 0x93, 0x9a, 0x91, // 西班牙语
		0xa0, 0xa8, 0xb9, 0xa7, 0xa2, 0xaa, 0xae, 0xb4, 0xbb, 0xab, 0xaf, 0x80, 0x88, 0x99, 0x87, 0x82, 0x8a, 0x8e, 0x94, 0x9b, 0x8b, 0x8f: // 法语
		return true
	}
	return false
}

// splitAndMergeWords 对应 sherpa 的 SplitUtf8 + MergeCharactersIntoWords：
// 先按 UTF-8 码点切分，再合并连续 ASCII 字母/数字等单字节词，丢弃空格，保留标点。
func splitAndMergeWords(s string) []string {
	var raw []string
	for i := 0; i < len(s); {
		c := s[i]
		numBytes := 0
		for mask := byte(0x80); mask != 0 && c&mask != 0; mask >>= 1 {
			numBytes++
		}
		if numBytes == 0 {
			raw = append(raw, s[i:i+1])
			i++
		} else if numBytes >= 2 && numBytes <= 4 && i+numBytes <= len(s) {
			raw = append(raw, s[i:i+numBytes])
			i += numBytes
		} else {
			// 与 sherpa 一致：跳过非法字节。
			i++
		}
	}
	var out []string
	prev := -1
	flush := func(end int) {
		if prev == -1 {
			return
		}
		var b strings.Builder
		for ; prev < end; prev++ {
			b.WriteString(raw[prev])
		}
		prev = -1
		if b.Len() > 0 {
			out = append(out, b.String())
		}
	}
	for i := 0; i < len(raw); {
		w := raw[i]
		if len(w) >= 3 || (len(w) == 2 && !isSpecialWord(w)) ||
			(len(w) == 1 && (isPunctForMerge(w[0]) || isASCIISpace(w[0]))) {
			flush(i)
			if !isASCIISpace(w[0]) {
				out = append(out, w)
			}
			i++
			continue
		}
		if len(w) == 1 || (len(w) == 2 && isSpecialWord(w)) {
			if prev == -1 {
				prev = i
			}
			i++
			continue
		}
		i++
	}
	flush(len(raw))
	return out
}

// phraseMatch 对应 sherpa 的 PhraseMatcher：对非 ASCII 字母/标点开头的词，向前贪心
// 尝试最多 10 个 word，选择最长的 lexicon 词；候选不能以 ASCII 字母/标点结尾。
func phraseMatch(words []string, lexWords map[string]struct{}) []string {
	const maxSearchLen = 10
	out := make([]string, 0, len(words))
	n := len(words)
	for i := 0; i < n; {
		start := i
		w := ""
		if len(words[i]) > 0 && !isAlphaOrPunctByte(words[i][0]) {
			end := i + maxSearchLen - 1
			if end > n-1 {
				end = n - 1
			}
			for end > start {
				var b strings.Builder
				for k := start; k <= end; k++ {
					b.WriteString(words[k])
				}
				thisWord := b.String()
				if len(thisWord) > 0 && isAlphaOrPunctByte(thisWord[len(thisWord)-1]) {
					end--
					continue
				}
				if _, ok := lexWords[thisWord]; ok {
					i = end + 1
					w = thisWord
					break
				}
				end--
			}
		}
		if w == "" {
			w = words[i]
			i++
		}
		out = append(out, w)
	}
	return out
}
