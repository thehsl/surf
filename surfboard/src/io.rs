use std::fs::File;
use std::io::{self, BufRead, BufReader, BufWriter, Write};
use std::path::Path;
use std::process::{Child, Command, Stdio};

const IO_BUF_CAPACITY: usize = 1 << 20;

pub struct TextReader {
    inner: Box<dyn BufRead>,
    child: Option<Child>,
}

impl TextReader {
    pub fn open(path: &Path) -> io::Result<Self> {
        if path.to_str().is_some_and(|s| s.ends_with(".gz")) {
            let mut child = Command::new("gzip")
                .arg("-dc")
                .arg(path)
                .stdout(Stdio::piped())
                .stderr(Stdio::inherit())
                .spawn()?;
            let out = child
                .stdout
                .take()
                .ok_or_else(|| io::Error::other("failed to capture gzip stdout"))?;
            Ok(Self {
                inner: Box::new(BufReader::with_capacity(IO_BUF_CAPACITY, out)),
                child: Some(child),
            })
        } else {
            Ok(Self {
                inner: Box::new(BufReader::with_capacity(IO_BUF_CAPACITY, File::open(path)?)),
                child: None,
            })
        }
    }

    pub fn reader(&mut self) -> &mut dyn BufRead {
        &mut *self.inner
    }

    pub fn finish(mut self) -> io::Result<()> {
        drop(self.inner);
        if let Some(mut c) = self.child.take() {
            let st = c.wait()?;
            if !st.success() {
                return Err(io::Error::other(format!("gzip decompression failed: {st}")));
            }
        }
        Ok(())
    }
}

pub struct TextWriter {
    inner: Option<Box<dyn Write>>,
    child: Option<Child>,
}

impl TextWriter {
    pub fn create(path: &Path) -> io::Result<Self> {
        let file = File::create(path)?;
        if path.to_str().is_some_and(|s| s.ends_with(".gz")) {
            let mut child = Command::new("gzip")
                .arg("-c")
                .stdin(Stdio::piped())
                .stdout(Stdio::from(file))
                .stderr(Stdio::inherit())
                .spawn()?;
            let inp = child
                .stdin
                .take()
                .ok_or_else(|| io::Error::other("failed to capture gzip stdin"))?;
            Ok(Self {
                inner: Some(Box::new(BufWriter::with_capacity(IO_BUF_CAPACITY, inp))),
                child: Some(child),
            })
        } else {
            Ok(Self {
                inner: Some(Box::new(BufWriter::with_capacity(IO_BUF_CAPACITY, file))),
                child: None,
            })
        }
    }

    pub fn writer(&mut self) -> &mut dyn Write {
        self.inner.as_deref_mut().expect("writer already finished")
    }

    pub fn finish(mut self) -> io::Result<()> {
        if let Some(mut w) = self.inner.take() {
            w.flush()?;
        }
        if let Some(mut c) = self.child.take() {
            let st = c.wait()?;
            if !st.success() {
                return Err(io::Error::other(format!("gzip compression failed: {st}")));
            }
        }
        Ok(())
    }
}
