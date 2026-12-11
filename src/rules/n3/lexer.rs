use std::fmt;

#[derive(Clone, Debug, PartialEq)]
pub enum Token {
  // Prefixed name: ex:parent
  PrefixedName(String, String), // (prefix, local) e.g. ("ex", "parent")
  // Full IRI: <http://example.org/parent>
  Iri(String),
  // Variable: ?x
  Variable(String),
  // Keywords
  Prefix,  // @prefix
  Base,    // @base
  Implies, // =>
  // Punctuation
  LBrace,    // {
  RBrace,    // }
  LParen,    // (
  RParen,    // )
  Dot,       // .
  Semicolon, // ;
  Comma,     // ,
  // Literals
  StringLiteral(String),  // "hello"
  LangTag(String),        // @en (after string)
  DoubleCaret,            // ^^
  IntegerLiteral(String), // stored as string, parsed later
  DecimalLiteral(String), // `12.0`: digits on both sides of the dot
  // Special
  A, // 'a' shorthand for rdf:type
  // Property path operators
  Plus,     // +
  Star,     // *
  Pipe,     // |
  Slash,    // /
  Caret,    // ^
  Bang,     // !
  Question, // ? not followed by a variable-name character
}

impl fmt::Display for Token {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    match self {
      Token::PrefixedName(p, l) => write!(f, "{}:{}", p, l),
      Token::Iri(i) => write!(f, "<{}>", i),
      Token::Variable(v) => write!(f, "?{}", v),
      Token::Prefix => write!(f, "@prefix"),
      Token::Base => write!(f, "@base"),
      Token::Implies => write!(f, "=>"),
      Token::LBrace => write!(f, "{{"),
      Token::RBrace => write!(f, "}}"),
      Token::LParen => write!(f, "("),
      Token::RParen => write!(f, ")"),
      Token::Dot => write!(f, "."),
      Token::Semicolon => write!(f, ";"),
      Token::Comma => write!(f, ","),
      Token::StringLiteral(s) => write!(f, "\"{}\"", s),
      Token::LangTag(l) => write!(f, "@{}", l),
      Token::DoubleCaret => write!(f, "^^"),
      Token::IntegerLiteral(n) => write!(f, "{}", n),
      Token::DecimalLiteral(n) => write!(f, "{}", n),
      Token::A => write!(f, "a"),
      Token::Plus => write!(f, "+"),
      Token::Star => write!(f, "*"),
      Token::Pipe => write!(f, "|"),
      Token::Slash => write!(f, "/"),
      Token::Caret => write!(f, "^"),
      Token::Bang => write!(f, "!"),
      Token::Question => write!(f, "?"),
    }
  }
}

#[derive(Debug)]
pub struct LexError {
  pub position: usize,
  pub message: String,
}

impl fmt::Display for LexError {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    write!(
      f,
      "Lex error at position {}: {}",
      self.position, self.message
    )
  }
}

pub type Spanned = (usize, Token, usize);

pub struct N3Lexer<'input> {
  input: &'input str,
  pos: usize,
}

impl<'input> N3Lexer<'input> {
  pub fn new(input: &'input str) -> Self {
    N3Lexer { input, pos: 0 }
  }

  fn remaining(&self) -> &'input str {
    &self.input[self.pos..]
  }

  fn skip_whitespace_and_comments(&mut self) {
    loop {
      let before = self.pos;
      // Whitespace
      let trimmed = self.remaining().trim_start();
      self.pos += self.remaining().len() - trimmed.len();
      // Line comments: # ...
      if self.remaining().starts_with('#') {
        if let Some(nl) = self.remaining().find('\n') {
          self.pos += nl + 1;
        } else {
          self.pos = self.input.len();
        }
      }
      if self.pos == before {
        break;
      }
    }
  }

  fn read_iri(&mut self) -> Result<Spanned, LexError> {
    let start = self.pos;
    assert!(self.remaining().starts_with('<'));
    self.pos += 1;
    let end_offset = self.remaining().find('>').ok_or(LexError {
      position: start,
      message: "Unterminated IRI".to_string(),
    })?;
    let iri = self.input[self.pos..self.pos + end_offset].to_string();
    self.pos += end_offset + 1;
    Ok((start, Token::Iri(iri), self.pos))
  }

  fn read_string(&mut self) -> Result<Spanned, LexError> {
    let start = self.pos;
    assert!(self.remaining().starts_with('"'));
    self.pos += 1;
    let mut s = String::new();
    let bytes = self.input.as_bytes();
    while self.pos < self.input.len() {
      let ch = bytes[self.pos] as char;
      if ch == '\\' {
        self.pos += 1;
        if self.pos < self.input.len() {
          let esc = bytes[self.pos] as char;
          match esc {
            'n' => s.push('\n'),
            't' => s.push('\t'),
            '\\' => s.push('\\'),
            '"' => s.push('"'),
            _ => {
              s.push('\\');
              s.push(esc);
            }
          }
          self.pos += 1;
        }
      } else if ch == '"' {
        self.pos += 1;
        return Ok((start, Token::StringLiteral(s), self.pos));
      } else {
        s.push(ch);
        self.pos += 1;
      }
    }
    Err(LexError {
      position: start,
      message: "Unterminated string".to_string(),
    })
  }

  fn read_prefixed_or_keyword(&mut self) -> Result<Spanned, LexError> {
    let start = self.pos;
    let rest = self.remaining();

    // @prefix
    if rest.starts_with("@prefix") {
      let after = rest.as_bytes().get(7).copied();
      if after.map_or(true, |b| b.is_ascii_whitespace()) {
        self.pos += 7;
        return Ok((start, Token::Prefix, self.pos));
      }
    }
    // @base
    if rest.starts_with("@base") {
      let after = rest.as_bytes().get(5).copied();
      if after.map_or(true, |b| b.is_ascii_whitespace()) {
        self.pos += 5;
        return Ok((start, Token::Base, self.pos));
      }
    }
    // @langTag (after string) — we detect lang tag: @[a-zA-Z]+
    if rest.starts_with('@') {
      self.pos += 1;
      let tag_start = self.pos;
      while self.pos < self.input.len() {
        let ch = self.input.as_bytes()[self.pos] as char;
        if ch.is_alphanumeric() || ch == '-' {
          self.pos += 1;
        } else {
          break;
        }
      }
      let tag = self.input[tag_start..self.pos].to_string();
      if tag.is_empty() {
        return Err(LexError {
          position: start,
          message: "Empty @-tag".to_string(),
        });
      }
      return Ok((start, Token::LangTag(tag), self.pos));
    }

    // 'a' keyword (must be followed by whitespace, end, `}`, `.` or a path char)
    if rest.starts_with('a') {
      let after = rest.as_bytes().get(1).copied();
      if after.map_or(true, |b| b.is_ascii_whitespace() || b"}.+*?|/()^!".contains(&b)) {
        self.pos += 1;
        return Ok((start, Token::A, self.pos));
      }
    }

    // Prefixed name or bare local: prefix:local or :local
    self.read_pname(start)
  }

  fn read_pname(&mut self, start: usize) -> Result<Spanned, LexError> {
    let mut prefix = String::new();
    let bytes = self.input.as_bytes();

    // Read prefix part (before ':')
    while self.pos < self.input.len() {
      let ch = bytes[self.pos] as char;
      if ch == ':' {
        self.pos += 1; // consume ':'
        break;
      } else if ch.is_alphanumeric() || ch == '_' || ch == '-' {
        prefix.push(ch);
        self.pos += 1;
      } else {
        return Err(LexError {
          position: start,
          message: format!("Unexpected character '{}' in name", ch),
        });
      }
    }

    // Read local part (after ':')
    let mut local = String::new();
    while self.pos < self.input.len() {
      let ch = bytes[self.pos] as char;
      if ch.is_alphanumeric() || ch == '_' || ch == '-' || ch == '.' {
        // Handle trailing dots carefully — dot can't be last char of local
        if ch == '.' {
          // Peek ahead
          let next = bytes.get(self.pos + 1).copied();
          if next.map_or(false, |b| {
            let c = b as char;
            c.is_alphanumeric() || c == '_' || c == '-'
          }) {
            local.push(ch);
            self.pos += 1;
          } else {
            break; // This dot is the statement terminator
          }
        } else {
          local.push(ch);
          self.pos += 1;
        }
      } else {
        break;
      }
    }

    Ok((start, Token::PrefixedName(prefix, local), self.pos))
  }

  fn read_variable(&mut self) -> Result<Spanned, LexError> {
    let start = self.pos;
    assert!(self.remaining().starts_with('?'));
    self.pos += 1;
    let var_start = self.pos;
    while self.pos < self.input.len() {
      let ch = self.input.as_bytes()[self.pos] as char;
      if ch.is_alphanumeric() || ch == '_' {
        self.pos += 1;
      } else {
        break;
      }
    }
    let name = self.input[var_start..self.pos].to_string();
    if name.is_empty() {
      return Err(LexError {
        position: start,
        message: "Empty variable name".to_string(),
      });
    }
    Ok((start, Token::Variable(name), self.pos))
  }

  fn read_integer(&mut self) -> Result<Spanned, LexError> {
    let start = self.pos;
    if self.remaining().starts_with(['-', '+']) {
      self.pos += 1;
    }
    while self.pos < self.input.len() {
      if self.input.as_bytes()[self.pos].is_ascii_digit() {
        self.pos += 1;
      } else {
        break;
      }
    }
    let text = &self.input[start..self.pos];
    if text == "-" || text == "+" || text.is_empty() {
      return Err(LexError {
        position: start,
        message: format!("Invalid integer: {}", text),
      });
    }
    // `12.0` is a decimal; `12.` leaves the dot as the statement terminator.
    let bytes = self.input.as_bytes();
    if bytes.get(self.pos) == Some(&b'.')
      && bytes.get(self.pos + 1).is_some_and(u8::is_ascii_digit)
    {
      self.pos += 1;
      while bytes.get(self.pos).is_some_and(u8::is_ascii_digit) {
        self.pos += 1;
      }
      let text = &self.input[start..self.pos];
      return Ok((start, Token::DecimalLiteral(text.to_string()), self.pos));
    }
    Ok((start, Token::IntegerLiteral(text.to_string()), self.pos))
  }
}

impl<'input> Iterator for N3Lexer<'input> {
  type Item = Result<Spanned, LexError>;

  fn next(&mut self) -> Option<Self::Item> {
    self.skip_whitespace_and_comments();
    if self.pos >= self.input.len() {
      return None;
    }

    let rest = self.remaining();
    let start = self.pos;

    let result = match rest.as_bytes()[0] as char {
      '<' => self.read_iri(),
      '"' => self.read_string(),
      '?' if rest[1..]
        .chars()
        .next()
        .is_some_and(|c| c.is_alphanumeric() || c == '_') =>
      {
        self.read_variable()
      }
      '{' => {
        self.pos += 1;
        Ok((start, Token::LBrace, self.pos))
      }
      '}' => {
        self.pos += 1;
        Ok((start, Token::RBrace, self.pos))
      }
      '(' => {
        self.pos += 1;
        Ok((start, Token::LParen, self.pos))
      }
      ')' => {
        self.pos += 1;
        Ok((start, Token::RParen, self.pos))
      }
      '.' => {
        self.pos += 1;
        Ok((start, Token::Dot, self.pos))
      }
      ';' => {
        self.pos += 1;
        Ok((start, Token::Semicolon, self.pos))
      }
      ',' => {
        self.pos += 1;
        Ok((start, Token::Comma, self.pos))
      }
      '=' if rest.len() > 1 && rest.as_bytes()[1] == b'>' => {
        self.pos += 2;
        Ok((start, Token::Implies, self.pos))
      }
      '^' if rest.len() > 1 && rest.as_bytes()[1] == b'^' => {
        self.pos += 2;
        Ok((start, Token::DoubleCaret, self.pos))
      }
      '+' if rest.as_bytes().get(1).is_some_and(u8::is_ascii_digit) => self.read_integer(),
      c @ ('+' | '*' | '|' | '/' | '^' | '!' | '?') => {
        self.pos += 1;
        let tok = match c {
          '+' => Token::Plus,
          '*' => Token::Star,
          '|' => Token::Pipe,
          '/' => Token::Slash,
          '^' => Token::Caret,
          '!' => Token::Bang,
          _ => Token::Question,
        };
        Ok((start, tok, self.pos))
      }
      '@' | 'a'..='z' | 'A'..='Z' | '_' => self.read_prefixed_or_keyword(),
      ':' => self.read_pname(start),
      '0'..='9' | '-' => self.read_integer(),
      ch => {
        self.pos += 1;
        Err(LexError {
          position: start,
          message: format!("Unexpected character: '{}'", ch),
        })
      }
    };

    Some(result)
  }
}

#[cfg(test)]
mod tests {
  use super::Token::*;
  use super::*;

  fn lex(s: &str) -> Vec<Token> {
    N3Lexer::new(s).map(|r| r.unwrap().1).collect()
  }

  fn pn(p: &str, l: &str) -> Token {
    PrefixedName(p.into(), l.into())
  }

  #[test]
  fn postfix_operators() {
    assert_eq!(lex("ex:p+"), [pn("ex", "p"), Plus]);
    assert_eq!(lex("ex:p*"), [pn("ex", "p"), Star]);
    assert_eq!(lex("ex:p?"), [pn("ex", "p"), Question]);
    assert_eq!(lex("ex:p? ?me"), [pn("ex", "p"), Question, Variable("me".into())]);
    assert_eq!(lex("?x"), [Variable("x".into())]);
  }

  #[test]
  fn prefix_and_infix_operators() {
    assert_eq!(lex("^ex:p"), [Caret, pn("ex", "p")]);
    assert_eq!(
      lex("!(ex:p|ex:q)"),
      [Bang, LParen, pn("ex", "p"), Pipe, pn("ex", "q"), RParen]
    );
    assert_eq!(lex("ex:a/ex:b"), [pn("ex", "a"), Slash, pn("ex", "b")]);
    assert_eq!(
      lex("(ex:a|ex:b)+"),
      [LParen, pn("ex", "a"), Pipe, pn("ex", "b"), RParen, Plus]
    );
  }

  #[test]
  fn keyword_a_in_paths() {
    assert_eq!(lex("a/ex:b"), [A, Slash, pn("ex", "b")]);
    assert_eq!(lex("a+"), [A, Plus]);
    assert_eq!(lex("(a|ex:b)"), [LParen, A, Pipe, pn("ex", "b"), RParen]);
    assert_eq!(lex("ab:c a:b"), [pn("ab", "c"), pn("a", "b")]);
  }

  #[test]
  fn existing_syntax_unchanged() {
    assert_eq!(
      lex("\"1\"^^xsd:int"),
      [StringLiteral("1".into()), DoubleCaret, pn("xsd", "int")]
    );
    assert_eq!(lex("+1"), [IntegerLiteral("+1".into())]);
    assert_eq!(lex("+1.5"), [DecimalLiteral("+1.5".into())]);
    assert_eq!(lex("-2"), [IntegerLiteral("-2".into())]);
    assert_eq!(lex("<http://x/y>"), [Iri("http://x/y".into())]);
    assert_eq!(lex("<http://x/y#z>"), [Iri("http://x/y#z".into())]);
    assert_eq!(lex("ex:p # c + * /"), [pn("ex", "p")]);
  }
}
