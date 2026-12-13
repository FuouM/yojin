//! Peak activation memory of an ONNX graph, read from the file without ONNX
//! Runtime: a liveness walk over the nodes in file order, for planning the
//! memory a model needs before loading it ([`crate::plan`]).
//!
//! Shapes are inferred node by node from the graph inputs (free dimensions
//! pinned by the caller). Small constants (at most 64 elements:
//! shape vectors, axes, pads, scales) are evaluated along the way, so the
//! shape arithmetic of exported transformer and RNN graphs (`Shape` ->
//! `Gather` -> `Concat` -> `Reshape`) resolves. A tensor whose shape cannot
//! be inferred counts as large as the largest known one.
//!
//! The protobuf reader streams the file and seeks over tensor data beyond
//! those small constants, so a 60 MB model costs a few kilobytes of reads
//! beyond its graph structure.

use std::{
    collections::HashMap,
    fs::File,
    io::{BufReader, Read},
    path::Path,
};

use anyhow::{Context, Result, bail, ensure};

/// Elements of a constant the walk evaluates: enough for shape vectors,
/// axes, pads and scales; larger tensors are only shapes.
const MAX_VALUES: usize = 64;

/// A tensor's static shape and element size in bytes.
#[derive(Debug, Clone, PartialEq)]
struct Shape {
    dims: Vec<i64>,
    elem: u64,
}

impl Shape {
    fn bytes(&self) -> u64 {
        self.dims.iter().map(|&d| d.max(0) as u64).product::<u64>() * self.elem
    }

    fn numel(&self) -> Option<usize> {
        self.dims.iter().try_fold(1usize, |n, &d| n.checked_mul(usize::try_from(d).ok()?))
    }
}

/// A small tensor's elements; integers (booleans as 0/1) when `int`.
#[derive(Debug, Clone, PartialEq)]
struct Values {
    data: Vec<f64>,
    int: bool,
}

/// What the walk knows of a tensor: its shape, and its values when small.
#[derive(Debug, Clone, PartialEq)]
struct Tensor {
    shape: Shape,
    values: Option<Values>,
}

#[derive(Debug)]
enum Dim {
    Value(i64),
    Param(String),
    Unknown,
}

/// A graph input or output as declared.
#[derive(Debug)]
struct Declared {
    name: String,
    dims: Vec<Dim>,
    elem: u64,
}

#[derive(Debug)]
enum Attr {
    Int(i64),
    Ints(Vec<i64>),
    Float(f32),
    Floats(Vec<f64>),
    Str(String),
    Tensor(Tensor),
    Other,
}

#[derive(Debug, Default)]
struct Node {
    op: String,
    inputs: Vec<String>,
    outputs: Vec<String>,
    attrs: Vec<(String, Attr)>,
}

impl Node {
    fn attr(&self, name: &str) -> Option<&Attr> {
        self.attrs.iter().find_map(|(n, a)| (n == name).then_some(a))
    }

    fn int(&self, name: &str) -> Option<i64> {
        match self.attr(name)? {
            Attr::Int(v) => Some(*v),
            _ => None,
        }
    }

    fn ints(&self, name: &str) -> Option<&[i64]> {
        match self.attr(name)? {
            Attr::Ints(v) => Some(v),
            _ => None,
        }
    }

    fn floats(&self, name: &str) -> Option<&[f64]> {
        match self.attr(name)? {
            Attr::Floats(v) => Some(v),
            _ => None,
        }
    }

    fn str(&self, name: &str) -> Option<&str> {
        match self.attr(name)? {
            Attr::Str(v) => Some(v),
            _ => None,
        }
    }
}

/// An ONNX graph's structure: nodes, declared inputs/outputs, weight shapes
/// (and the values of small ones).
#[derive(Debug, Default)]
pub struct Graph {
    nodes: Vec<Node>,
    inputs: Vec<Declared>,
    outputs: Vec<Declared>,
    weights: HashMap<String, Tensor>,
}

impl Graph {
    pub fn read(path: &Path) -> Result<Self> {
        let file = File::open(path).with_context(|| format!("opening {}", path.display()))?;
        let len = file.metadata()?.len();
        let mut src = Src { r: BufReader::new(file), pos: 0 };
        let mut graph = None;
        src.message(len, |s, n, f| {
            if let (7, Field::Len(end)) = (n, f) {
                graph = Some(parse_graph(s, end)?);
            }
            Ok(())
        })
        .with_context(|| format!("reading the ONNX graph of {}", path.display()))?;
        graph.with_context(|| format!("{}: no graph", path.display()))
    }

    /// Peak bytes of the tensors alive at once when the nodes run in file
    /// order (graph inputs included, weights excluded), with the graph inputs'
    /// free dimensions set from `dims` (name, size).
    pub fn peak_live(&self, dims: &[(&str, i64)]) -> Result<u64> {
        let (inputs, mut known) = self.known(dims)?;
        for o in &self.outputs {
            if let Some(shape) = resolve(o, dims) {
                known.entry(&o.name).or_insert(Tensor { shape, values: None });
            }
        }
        let largest = known.values().map(|t| t.shape.bytes()).max().unwrap_or(0);
        let size = |name: &str| known.get(name).map_or(largest, |t| t.shape.bytes());
        let mut last: HashMap<&str, usize> = HashMap::new();
        for (i, node) in self.nodes.iter().enumerate() {
            for x in &node.inputs {
                last.insert(x, i);
            }
        }
        for o in &self.outputs {
            last.insert(&o.name, self.nodes.len());
        }
        let mut live: u64 = inputs.iter().map(|i| size(&i.name)).sum();
        let mut top = live;
        let mut seen: Vec<&str> = Vec::new();
        for (i, node) in self.nodes.iter().enumerate() {
            live += node.outputs.iter().filter(|o| !o.is_empty()).map(|o| size(o)).sum::<u64>();
            top = top.max(live);
            seen.clear();
            for x in node.inputs.iter().chain(&node.outputs) {
                let x = x.as_str();
                if x.is_empty() || self.weights.contains_key(x) || seen.contains(&x) {
                    continue;
                }
                seen.push(x);
                if last.get(x).is_none_or(|&l| l == i) {
                    live = live.saturating_sub(size(x));
                }
            }
        }
        Ok(top)
    }

    /// The graph inputs (initializers excluded) and every node output whose
    /// shape the walk infers.
    fn known(&self, dims: &[(&str, i64)]) -> Result<(Vec<&Declared>, HashMap<&str, Tensor>)> {
        let mut known: HashMap<&str, Tensor> = HashMap::new();
        let inputs: Vec<&Declared> = self.inputs.iter().filter(|i| !self.weights.contains_key(&i.name)).collect();
        for i in &inputs {
            let shape = resolve(i, dims).with_context(|| format!("graph input {} has a free dimension; pin it", i.name))?;
            known.insert(&i.name, Tensor { shape, values: None });
        }
        for node in &self.nodes {
            let outs = {
                let ins: Vec<Option<&Tensor>> = node
                    .inputs
                    .iter()
                    .map(|n| if n.is_empty() { None } else { known.get(n.as_str()).or_else(|| self.weights.get(n)) })
                    .collect();
                infer(node, &ins)
            };
            for (name, t) in node.outputs.iter().zip(outs) {
                if let (false, Some(t)) = (name.is_empty(), t) {
                    known.insert(name, t);
                }
            }
        }
        Ok((inputs, known))
    }

    /// Node outputs with an inferred shape, all node outputs, and the
    /// unresolved ones per operator.
    #[cfg(test)]
    fn coverage(&self, dims: &[(&str, i64)]) -> Result<(usize, usize, std::collections::BTreeMap<String, usize>)> {
        let (_, known) = self.known(dims)?;
        let (mut found, mut total, mut missing) = (0, 0, std::collections::BTreeMap::new());
        for node in &self.nodes {
            for o in node.outputs.iter().filter(|o| !o.is_empty()) {
                total += 1;
                if known.contains_key(o.as_str()) {
                    found += 1;
                } else {
                    *missing.entry(node.op.clone()).or_insert(0) += 1;
                }
            }
        }
        Ok((found, total, missing))
    }
}

/// A declared tensor's shape with its free dimensions from `dims`.
fn resolve(d: &Declared, dims: &[(&str, i64)]) -> Option<Shape> {
    let resolved = d
        .dims
        .iter()
        .map(|dim| match dim {
            Dim::Value(v) => Some(*v),
            Dim::Param(p) => dims.iter().find(|(n, _)| n == p).map(|(_, v)| *v),
            Dim::Unknown => None,
        })
        .collect::<Option<Vec<_>>>()?;
    Some(Shape { dims: resolved, elem: d.elem })
}

// ---------------------------------------------------------------- inference

/// A node's inputs as the walk knows them.
struct Ins<'a> {
    node: &'a Node,
    ins: &'a [Option<&'a Tensor>],
}

impl<'a> Ins<'a> {
    fn tensor(&self, i: usize) -> Option<&'a Tensor> {
        self.ins.get(i).copied().flatten()
    }

    fn shape(&self, i: usize) -> Option<&'a Shape> {
        self.tensor(i).map(|t| &t.shape)
    }

    fn values(&self, i: usize) -> Option<&'a Values> {
        self.tensor(i)?.values.as_ref()
    }

    fn ints(&self, i: usize) -> Option<Vec<i64>> {
        Some(self.values(i)?.data.iter().map(|&v| v as i64).collect())
    }

    /// Input `i` is given (optional inputs may be absent or named "").
    fn present(&self, i: usize) -> bool {
        self.node.inputs.get(i).is_some_and(|n| !n.is_empty())
    }

    /// An operand that moved from attribute `attr` to input `i` across
    /// opsets: `None` when the input is given but unknown, `Some(None)` when
    /// neither is given.
    fn operand(&self, i: usize, attr: &str) -> Option<Option<Vec<i64>>> {
        if self.present(i) { self.ints(i).map(Some) } else { Some(self.node.ints(attr).map(<[i64]>::to_vec)) }
    }

    fn count(&self) -> usize {
        self.node.inputs.len()
    }
}

/// `axis` (negative counts from the end) within `rank`.
fn axis(a: i64, rank: usize) -> Option<usize> {
    let r = rank as i64;
    let a = if a < 0 { a + r } else { a };
    (0..r).contains(&a).then_some(a as usize)
}

/// Every output of `node` the walk can infer, in output order.
fn infer(node: &Node, ins: &[Option<&Tensor>]) -> Vec<Option<Tensor>> {
    let x = Ins { node, ins };
    let mut shapes = match node.op.as_str() {
        "Constant" => return vec![constant(node)],
        "Split" => split(&x),
        "LSTM" | "GRU" | "RNN" => rnn(&x),
        "LayerNormalization" => layer_norm(&x),
        _ => vec![shape(&x)],
    };
    shapes.resize(node.outputs.len(), None);
    let mut values = shapes.first().and_then(Option::as_ref).and_then(|s| {
        let n = s.numel().filter(|&n| n <= MAX_VALUES)?;
        evaluate(&x, s, n).filter(|v| v.data.len() == n)
    });
    shapes.into_iter().map(|s| s.map(|shape| Tensor { shape, values: values.take() })).collect()
}

/// The first output's shape, for operators with one output (or whose other
/// outputs the walk does not model).
fn shape(x: &Ins) -> Option<Shape> {
    let node = x.node;
    let first = || x.shape(0).cloned();
    let with_dims = |dims: Vec<i64>| -> Option<Shape> { Some(Shape { dims, elem: x.shape(0)?.elem }) };
    match node.op.as_str() {
        "Relu"
        | "LeakyRelu"
        | "Elu"
        | "Selu"
        | "Celu"
        | "PRelu"
        | "Sigmoid"
        | "HardSigmoid"
        | "HardSwish"
        | "Mish"
        | "Tanh"
        | "Softplus"
        | "Softsign"
        | "Gelu"
        | "Erf"
        | "Exp"
        | "Log"
        | "Sqrt"
        | "Abs"
        | "Neg"
        | "Sign"
        | "Floor"
        | "Ceil"
        | "Round"
        | "Reciprocal"
        | "Sin"
        | "Cos"
        | "Tan"
        | "Asin"
        | "Acos"
        | "Atan"
        | "Sinh"
        | "Cosh"
        | "Identity"
        | "Dropout"
        | "Softmax"
        | "LogSoftmax"
        | "Hardmax"
        | "Clip"
        | "BatchNormalization"
        | "InstanceNormalization"
        | "GroupNormalization"
        | "LpNormalization"
        | "CumSum"
        | "Trilu"
        | "Shrink"
        | "ThresholdedRelu"
        | "ScatterND"
        | "ScatterElements" => first(),
        "Not" | "IsNaN" | "IsInf" => Some(Shape { elem: 1, ..x.shape(0)?.clone() }),
        "Add" | "Sub" | "Mul" | "Div" | "Pow" | "Max" | "Min" | "Sum" | "Mean" | "Mod" => broadcast_all(x, x.shape(0)?.elem),
        "Equal" | "Less" | "Greater" | "LessOrEqual" | "GreaterOrEqual" | "And" | "Or" | "Xor" => broadcast_all(x, 1),
        "Where" => broadcast_all(x, x.shape(1)?.elem),
        "Cast" => Some(Shape { dims: x.shape(0)?.dims.clone(), elem: elem_size(node.int("to")? as u64) }),
        "CastLike" => Some(Shape { dims: x.shape(0)?.dims.clone(), elem: x.shape(1)?.elem }),
        "Shape" => {
            let (a, b) = shape_range(node, x.shape(0)?.dims.len());
            Some(Shape { dims: vec![(b - a) as i64], elem: 8 })
        }
        "Size" => Some(Shape { dims: Vec::new(), elem: 8 }),
        "Transpose" => {
            let s = x.shape(0)?;
            let dims = match node.ints("perm") {
                Some(perm) => perm.iter().map(|&p| s.dims.get(usize::try_from(p).ok()?).copied()).collect::<Option<_>>()?,
                None => s.dims.iter().rev().copied().collect(),
            };
            with_dims(dims)
        }
        "MatMul" => matmul(x.shape(0)?, x.shape(1)?),
        "Gemm" => {
            let (a, b) = (x.shape(0)?, x.shape(1)?);
            if a.dims.len() != 2 || b.dims.len() != 2 {
                return None;
            }
            let m = if node.int("transA") == Some(1) { a.dims[1] } else { a.dims[0] };
            let n = if node.int("transB") == Some(1) { b.dims[0] } else { b.dims[1] };
            with_dims(vec![m, n])
        }
        "Conv" | "ConvTranspose" => conv(node, x.shape(0)?, x.shape(1)?),
        "Reshape" => reshape(x),
        "Flatten" => {
            let s = x.shape(0)?;
            let r = s.dims.len() as i64;
            let a = node.int("axis").unwrap_or(1);
            let a = if a < 0 { a + r } else { a };
            if !(0..=r).contains(&a) {
                return None;
            }
            let (head, tail) = s.dims.split_at(a as usize);
            with_dims(vec![head.iter().product(), tail.iter().product()])
        }
        "Unsqueeze" => {
            let s = x.shape(0)?;
            let axes = x.operand(1, "axes")??;
            let n = s.dims.len() + axes.len();
            let mut at: Vec<usize> = axes.iter().map(|&a| axis(a, n)).collect::<Option<_>>()?;
            at.sort_unstable();
            at.dedup();
            if at.len() != axes.len() {
                return None;
            }
            let mut src = s.dims.iter();
            with_dims((0..n).map(|i| if at.binary_search(&i).is_ok() { Some(1) } else { src.next().copied() }).collect::<Option<_>>()?)
        }
        "Squeeze" => {
            let s = x.shape(0)?;
            let dims = match x.operand(1, "axes")? {
                None => s.dims.iter().copied().filter(|&d| d != 1).collect(),
                Some(axes) => {
                    let at: Vec<usize> = axes.iter().map(|&a| axis(a, s.dims.len())).collect::<Option<_>>()?;
                    s.dims.iter().enumerate().filter(|(i, _)| !at.contains(i)).map(|(_, &d)| d).collect()
                }
            };
            with_dims(dims)
        }
        "Concat" => {
            let s = x.shape(0)?;
            let a = axis(node.int("axis")?, s.dims.len())?;
            let mut dims = s.dims.clone();
            dims[a] = 0;
            for i in 0..x.count() {
                let si = x.shape(i)?;
                if si.dims.len() != dims.len() {
                    return None;
                }
                dims[a] += si.dims[a];
            }
            with_dims(dims)
        }
        "Slice" => {
            let s = x.shape(0)?;
            let mut dims = s.dims.clone();
            for (a, start, end, step) in slice_params(x, s.dims.len())? {
                dims[a] = slice_axis(s.dims[a], start, end, step)?.1;
            }
            with_dims(dims)
        }
        "Gather" => {
            let (s, idx) = (x.shape(0)?, x.shape(1)?);
            let a = axis(node.int("axis").unwrap_or(0), s.dims.len())?;
            with_dims([&s.dims[..a], &idx.dims, &s.dims[a + 1..]].concat())
        }
        "GatherElements" => Some(Shape { dims: x.shape(1)?.dims.clone(), elem: x.shape(0)?.elem }),
        "Expand" => with_dims(broadcast(&x.shape(0)?.dims, &x.ints(1)?)?),
        "Tile" => {
            let (s, reps) = (x.shape(0)?, x.ints(1)?);
            if reps.len() != s.dims.len() {
                return None;
            }
            with_dims(s.dims.iter().zip(&reps).map(|(d, r)| d * r).collect())
        }
        "Pad" => {
            let s = x.shape(0)?;
            let r = s.dims.len();
            let pads = if x.present(1) { x.ints(1)? } else { node.ints("pads")?.to_vec() };
            let axes: Vec<usize> =
                if x.present(3) { x.ints(3)?.iter().map(|&a| axis(a, r)).collect::<Option<_>>()? } else { (0..r).collect() };
            if pads.len() != 2 * axes.len() {
                return None;
            }
            let mut dims = s.dims.clone();
            for (k, &a) in axes.iter().enumerate() {
                dims[a] += pads[k] + pads[k + axes.len()];
            }
            dims.iter().all(|&d| d >= 0).then(|| with_dims(dims))?
        }
        "ReduceMean" | "ReduceSum" | "ReduceMax" | "ReduceMin" | "ReduceProd" | "ReduceL1" | "ReduceL2" | "ReduceSumSquare"
        | "ReduceLogSum" | "ReduceLogSumExp" => reduce(x),
        "ArgMax" | "ArgMin" => {
            let s = x.shape(0)?;
            let a = axis(node.int("axis").unwrap_or(0), s.dims.len())?;
            let keep = node.int("keepdims").unwrap_or(1) != 0;
            let dims = (0..s.dims.len()).filter_map(|i| if i == a { keep.then_some(1) } else { Some(s.dims[i]) }).collect();
            Some(Shape { dims, elem: 8 })
        }
        "GlobalAveragePool" | "GlobalMaxPool" => {
            let s = x.shape(0)?;
            with_dims(s.dims.iter().enumerate().map(|(i, &d)| if i < 2 { d } else { 1 }).collect())
        }
        "ConstantOfShape" => {
            let elem = match node.attr("value") {
                Some(Attr::Tensor(t)) => t.shape.elem,
                _ => 4,
            };
            Some(Shape { dims: x.ints(0)?, elem })
        }
        "Range" => {
            let n = range_len(x)?;
            with_dims(vec![n as i64])
        }
        "Einsum" => einsum(x),
        "Resize" | "Upsample" => resize(x),
        "DepthToSpace" | "SpaceToDepth" => {
            let s = x.shape(0)?;
            let b = node.int("blocksize")?;
            let [n, c, h, w] = s.dims[..] else { return None };
            let dims = if node.op == "DepthToSpace" {
                if b <= 0 || c % (b * b) != 0 {
                    return None;
                }
                vec![n, c / (b * b), h * b, w * b]
            } else {
                if b <= 0 || h % b != 0 || w % b != 0 {
                    return None;
                }
                vec![n, c * b * b, h / b, w / b]
            };
            with_dims(dims)
        }
        _ => None,
    }
}

/// Numpy broadcasting over every input, with element size `elem`.
fn broadcast_all(x: &Ins, elem: u64) -> Option<Shape> {
    let mut dims = Vec::new();
    for i in 0..x.count() {
        dims = broadcast(&dims, &x.shape(i)?.dims)?;
    }
    Some(Shape { dims, elem })
}

/// Numpy (multidirectional) broadcasting.
fn broadcast(a: &[i64], b: &[i64]) -> Option<Vec<i64>> {
    let n = a.len().max(b.len());
    let at = |d: &[i64], i: usize| if i + d.len() >= n { d[i + d.len() - n] } else { 1 };
    (0..n)
        .map(|i| match (at(a, i), at(b, i)) {
            (x, y) if x == y || y == 1 => Some(x),
            (1, y) => Some(y),
            _ => None,
        })
        .collect()
}

fn matmul(a: &Shape, b: &Shape) -> Option<Shape> {
    let mut ad = a.dims.clone();
    let mut bd = b.dims.clone();
    let (a1, b1) = (ad.len() == 1, bd.len() == 1);
    if a1 {
        ad.insert(0, 1);
    }
    if b1 {
        bd.push(1);
    }
    if ad.len() < 2 || bd.len() < 2 {
        return None;
    }
    let (n, k) = (ad[ad.len() - 2], ad[ad.len() - 1]);
    let (k2, m) = (bd[bd.len() - 2], bd[bd.len() - 1]);
    if k != k2 {
        return None;
    }
    let mut dims = broadcast(&ad[..ad.len() - 2], &bd[..bd.len() - 2])?;
    if !a1 {
        dims.push(n);
    }
    if !b1 {
        dims.push(m);
    }
    Some(Shape { dims, elem: a.elem })
}

/// `Reshape`: `0` copies the input dimension (unless `allowzero`), one `-1`
/// takes what is left.
fn reshape(x: &Ins) -> Option<Shape> {
    let s = x.shape(0)?;
    let target = x.ints(1)?;
    let allowzero = x.node.int("allowzero") == Some(1);
    let mut free = None;
    let mut dims = Vec::with_capacity(target.len());
    for (i, &d) in target.iter().enumerate() {
        dims.push(match d {
            0 if !allowzero => *s.dims.get(i)?,
            -1 if free.is_none() => {
                free = Some(i);
                1
            }
            d if d >= 0 => d,
            _ => return None,
        });
    }
    let total: i64 = s.dims.iter().product();
    if let Some(i) = free {
        let rest: i64 = dims.iter().product();
        if rest == 0 || total % rest != 0 {
            return None;
        }
        dims[i] = total / rest;
    }
    (dims.iter().product::<i64>() == total).then_some(Shape { dims, elem: s.elem })
}

/// `Shape`'s `start`/`end` attributes, clamped to `rank`.
fn shape_range(node: &Node, rank: usize) -> (usize, usize) {
    let r = rank as i64;
    let fix = |v: i64| (if v < 0 { v + r } else { v }).clamp(0, r) as usize;
    let (a, b) = (fix(node.int("start").unwrap_or(0)), fix(node.int("end").unwrap_or(r)));
    (a, b.max(a))
}

/// `Slice` per sliced axis: (axis, start, end, step), from the inputs
/// (opset 10+) or the attributes (opset 1).
fn slice_params(x: &Ins, rank: usize) -> Option<Vec<(usize, i64, i64, i64)>> {
    let optional = |i: usize| if x.present(i) { x.ints(i).map(Some) } else { Some(None) };
    let (starts, ends, axes, steps) = if x.present(1) {
        (x.ints(1)?, x.ints(2)?, optional(3)?, optional(4)?)
    } else {
        (x.node.ints("starts")?.to_vec(), x.node.ints("ends")?.to_vec(), x.node.ints("axes").map(<[i64]>::to_vec), None)
    };
    if ends.len() != starts.len() {
        return None;
    }
    (0..starts.len())
        .map(|k| {
            let a = axes.as_ref().map_or(Some(k as i64), |a| a.get(k).copied())?;
            let step = steps.as_ref().map_or(Some(1), |s| s.get(k).copied())?;
            Some((axis(a, rank)?, starts[k], ends[k], step))
        })
        .collect()
}

/// One sliced axis of length `d` under ONNX's clamping: (first index, count).
fn slice_axis(d: i64, start: i64, end: i64, step: i64) -> Option<(i64, i64)> {
    if step == 0 {
        return None;
    }
    if d == 0 {
        return Some((0, 0));
    }
    let fix = |v: i64| if v < 0 { v.saturating_add(d) } else { v };
    let (s, e) = (fix(start), fix(end));
    Some(if step > 0 {
        let (s, e) = (s.clamp(0, d), e.clamp(0, d));
        (s, if e > s { (e - s - 1) / step + 1 } else { 0 })
    } else {
        let (s, e) = (s.clamp(0, d - 1), e.clamp(-1, d - 1));
        (s, if s > e { (s - e - 1) / step.checked_neg()? + 1 } else { 0 })
    })
}

fn reduce(x: &Ins) -> Option<Shape> {
    let s = x.shape(0)?;
    let r = s.dims.len();
    let keep = x.node.int("keepdims").unwrap_or(1) != 0;
    let axes = x.operand(1, "axes")?.unwrap_or_default();
    let at: Vec<usize> = if axes.is_empty() {
        if x.node.int("noop_with_empty_axes") == Some(1) {
            return Some(s.clone());
        }
        (0..r).collect()
    } else {
        axes.iter().map(|&a| axis(a, r)).collect::<Option<_>>()?
    };
    let dims = (0..r).filter_map(|i| if at.contains(&i) { keep.then_some(1) } else { Some(s.dims[i]) }).collect();
    Some(Shape { dims, elem: s.elem })
}

/// `Range` element count from its scalar start, limit and delta.
fn range_len(x: &Ins) -> Option<usize> {
    let scalar = |i: usize| x.values(i).and_then(|v| v.data.first().copied());
    let (start, limit, delta) = (scalar(0)?, scalar(1)?, scalar(2)?);
    if delta == 0.0 {
        return None;
    }
    Some(((limit - start) / delta).ceil().max(0.0) as usize)
}

/// `Einsum` without ellipses: every letter's size from the operands, the
/// output letters explicit or (implicit form) those used once, sorted.
fn einsum(x: &Ins) -> Option<Shape> {
    let eq: String = x.node.str("equation")?.chars().filter(|c| !c.is_whitespace()).collect();
    if eq.contains('.') {
        return None;
    }
    let (lhs, rhs) = match eq.split_once("->") {
        Some((l, r)) => (l, Some(r)),
        None => (eq.as_str(), None),
    };
    let terms: Vec<&str> = lhs.split(',').collect();
    if terms.len() != x.count() {
        return None;
    }
    let mut size: HashMap<char, i64> = HashMap::new();
    let mut uses: HashMap<char, usize> = HashMap::new();
    for (k, term) in terms.iter().enumerate() {
        let s = x.shape(k)?;
        if term.chars().count() != s.dims.len() {
            return None;
        }
        for (c, &d) in term.chars().zip(&s.dims) {
            *uses.entry(c).or_default() += 1;
            let e = size.entry(c).or_insert(d);
            if *e == 1 {
                *e = d;
            } else if d != 1 && d != *e {
                return None;
            }
        }
    }
    let out: Vec<char> = match rhs {
        Some(r) => r.chars().collect(),
        None => {
            let mut once: Vec<char> = uses.iter().filter(|(_, n)| **n == 1).map(|(c, _)| *c).collect();
            once.sort_unstable();
            once
        }
    };
    let dims = out.iter().map(|c| size.get(c).copied()).collect::<Option<_>>()?;
    Some(Shape { dims, elem: x.shape(0)?.elem })
}

/// `Resize` / `Upsample` over every axis: from `sizes`, else `floor(dim x scale)`.
fn resize(x: &Ins) -> Option<Shape> {
    let s = x.shape(0)?;
    if x.node.ints("axes").is_some() {
        return None;
    }
    let dims = if x.node.op == "Resize" && x.present(3) {
        x.ints(3)?
    } else {
        let at = if x.node.op == "Resize" { 2 } else { 1 };
        let scales = if x.present(at) { x.values(at)?.data.clone() } else { x.node.floats("scales")?.to_vec() };
        if scales.len() != s.dims.len() {
            return None;
        }
        s.dims.iter().zip(&scales).map(|(&d, &k)| (d as f64 * k).floor() as i64).collect()
    };
    (dims.len() == s.dims.len()).then_some(Shape { dims, elem: s.elem })
}

/// `Split` outputs along `axis`: sizes from the `split` input or attribute,
/// else equal parts (the last one smaller when the axis does not divide).
fn split(x: &Ins) -> Vec<Option<Shape>> {
    let n = x.node.outputs.len();
    let parts = || -> Option<Vec<Option<Shape>>> {
        let s = x.shape(0)?;
        let a = axis(x.node.int("axis").unwrap_or(0), s.dims.len())?;
        let d = s.dims[a];
        let sizes = match x.operand(1, "split")? {
            Some(sizes) => sizes,
            None => {
                let k = n as i64;
                let chunk = (d + k - 1) / k;
                (0..k).map(|i| chunk.min(d - chunk * i).max(0)).collect()
            }
        };
        if sizes.len() != n || sizes.iter().sum::<i64>() != d {
            return None;
        }
        Some(
            sizes
                .into_iter()
                .map(|size| {
                    let mut dims = s.dims.clone();
                    dims[a] = size;
                    Some(Shape { dims, elem: s.elem })
                })
                .collect(),
        )
    };
    parts().unwrap_or_else(|| vec![None; n])
}

/// `LSTM` / `GRU` / `RNN`: `Y` `[seq, directions, batch, hidden]`, `Y_h` (and
/// `LSTM`'s `Y_c`) `[directions, batch, hidden]`; batch first with `layout` 1.
fn rnn(x: &Ins) -> Vec<Option<Shape>> {
    let shapes = || -> Option<Vec<Option<Shape>>> {
        let s = x.shape(0)?;
        let [a, b, _] = s.dims[..] else { return None };
        let hidden = x.node.int("hidden_size")?;
        let dirs = if x.node.str("direction") == Some("bidirectional") { 2 } else { 1 };
        let batch_first = x.node.int("layout") == Some(1);
        let (seq, batch) = if batch_first { (b, a) } else { (a, b) };
        let (y, state) = if batch_first {
            (vec![batch, seq, dirs, hidden], vec![batch, dirs, hidden])
        } else {
            (vec![seq, dirs, batch, hidden], vec![dirs, batch, hidden])
        };
        let shape = |dims: Vec<i64>| Some(Shape { dims, elem: s.elem });
        Some(vec![shape(y), shape(state.clone()), shape(state)])
    };
    shapes().unwrap_or_default()
}

/// `LayerNormalization`: `Y` like the input; `Mean` and `InvStdDev` with
/// the normalized axes (from `axis` on) kept as 1.
fn layer_norm(x: &Ins) -> Vec<Option<Shape>> {
    let Some(s) = x.shape(0) else { return Vec::new() };
    let stats = axis(x.node.int("axis").unwrap_or(-1), s.dims.len())
        .map(|a| Shape { dims: s.dims.iter().enumerate().map(|(i, &d)| if i < a { d } else { 1 }).collect(), elem: 4 });
    vec![Some(s.clone()), stats.clone(), stats]
}

/// A `Constant` node's tensor.
fn constant(node: &Node) -> Option<Tensor> {
    let scalar =
        |v: f64, elem: u64, int: bool| Tensor { shape: Shape { dims: Vec::new(), elem }, values: Some(Values { data: vec![v], int }) };
    let list = |data: Vec<f64>, elem: u64, int: bool| Tensor {
        shape: Shape { dims: vec![data.len() as i64], elem },
        values: (data.len() <= MAX_VALUES).then_some(Values { data, int }),
    };
    node.attrs.iter().find_map(|(name, attr)| match (name.as_str(), attr) {
        ("value", Attr::Tensor(t)) => Some(t.clone()),
        ("value_int", Attr::Int(v)) => Some(scalar(*v as f64, 8, true)),
        ("value_ints", Attr::Ints(v)) => Some(list(v.iter().map(|&i| i as f64).collect(), 8, true)),
        ("value_float", Attr::Float(v)) => Some(scalar(f64::from(*v), 4, false)),
        ("value_floats", Attr::Floats(v)) => Some(list(v.clone(), 4, false)),
        _ => None,
    })
}

/// The first output's values when it has `n` (at most [`MAX_VALUES`])
/// elements and its inputs' values are known.
fn evaluate(x: &Ins, out: &Shape, n: usize) -> Option<Values> {
    let op = x.node.op.as_str();
    let ints = |data: Vec<f64>| Some(Values { data, int: true });
    match op {
        "Shape" => {
            let s = x.shape(0)?;
            let (a, b) = shape_range(x.node, s.dims.len());
            ints(s.dims[a..b].iter().map(|&d| d as f64).collect())
        }
        "Size" => ints(vec![x.shape(0)?.numel()? as f64]),
        "Identity" | "Reshape" | "Flatten" | "Unsqueeze" | "Squeeze" | "Dropout" => x.values(0).cloned(),
        "Cast" => {
            let v = x.values(0)?;
            Some(match x.node.int("to")? {
                9 => Values { data: v.data.iter().map(|&d| f64::from(u8::from(d != 0.0))).collect(), int: true },
                1 | 10 | 11 | 16 => Values { data: v.data.clone(), int: false },
                _ => Values { data: v.data.iter().map(|d| d.trunc()).collect(), int: true },
            })
        }
        "Gather" => {
            let (data, idx) = (x.values(0)?, x.values(1)?);
            if x.shape(0)?.dims.len() != 1 || axis(x.node.int("axis").unwrap_or(0), 1)? != 0 {
                return None;
            }
            let len = data.data.len() as i64;
            let picked = idx
                .data
                .iter()
                .map(|&i| {
                    let i = i as i64;
                    data.data.get(usize::try_from(if i < 0 { i + len } else { i }).ok()?).copied()
                })
                .collect::<Option<_>>()?;
            Some(Values { data: picked, int: data.int })
        }
        "Concat" => {
            let mut data = Vec::with_capacity(n);
            let mut int = true;
            for i in 0..x.count() {
                let v = x.values(i)?;
                if x.shape(i)?.dims.len() != 1 {
                    return None;
                }
                data.extend_from_slice(&v.data);
                int &= v.int;
            }
            Some(Values { data, int })
        }
        "Slice" => {
            let v = x.values(0)?;
            let d = i64::try_from(v.data.len()).ok()?;
            if x.shape(0)?.dims.len() != 1 {
                return None;
            }
            let (start, count, step) = match slice_params(x, 1)?[..] {
                [] => (0, d, 1),
                [(_, start, end, step)] => {
                    let (s, c) = slice_axis(d, start, end, step)?;
                    (s, c, step)
                }
                _ => return None,
            };
            let data = (0..count).map(|k| v.data.get(usize::try_from(start + k * step).ok()?).copied()).collect::<Option<_>>()?;
            Some(Values { data, int: v.int })
        }
        "Add" | "Sub" | "Mul" | "Div" | "Mod" | "Pow" => {
            if x.count() != 2 {
                return None;
            }
            let int = x.values(0)?.int && x.values(1)?.int;
            let fmod = x.node.int("fmod") == Some(1);
            let data = elementwise(x, out, n, |a| {
                let (p, q) = (a[0], a[1]);
                Some(match op {
                    "Add" => p + q,
                    "Sub" => p - q,
                    "Mul" => p * q,
                    "Div" if int => {
                        if q == 0.0 {
                            return None;
                        }
                        (p / q).trunc()
                    }
                    "Div" => p / q,
                    "Mod" => {
                        if int && q == 0.0 {
                            return None;
                        }
                        let r = p % q;
                        if !fmod && r != 0.0 && (r < 0.0) != (q < 0.0) { r + q } else { r }
                    }
                    _ => p.powf(q),
                })
            })?;
            Some(Values { data, int })
        }
        "Max" | "Min" | "Sum" => {
            let int = (0..x.count()).all(|i| x.values(i).is_some_and(|v| v.int));
            let fold: fn(f64, f64) -> f64 = match op {
                "Max" => f64::max,
                "Min" => f64::min,
                _ => |p, q| p + q,
            };
            let data = elementwise(x, out, n, |a| a.iter().copied().reduce(fold))?;
            Some(Values { data, int })
        }
        "Equal" | "Less" | "Greater" | "LessOrEqual" | "GreaterOrEqual" | "And" | "Or" | "Xor" => {
            let data = elementwise(x, out, n, |a| {
                let (p, q) = (*a.first()?, *a.get(1)?);
                let t = match op {
                    "Equal" => p == q,
                    "Less" => p < q,
                    "Greater" => p > q,
                    "LessOrEqual" => p <= q,
                    "GreaterOrEqual" => p >= q,
                    "And" => p != 0.0 && q != 0.0,
                    "Or" => p != 0.0 || q != 0.0,
                    _ => (p != 0.0) != (q != 0.0),
                };
                Some(f64::from(u8::from(t)))
            })?;
            ints(data)
        }
        "Neg" | "Abs" | "Sign" | "Floor" | "Ceil" | "Round" | "Sqrt" | "Not" => {
            let v = x.values(0)?;
            let data = v
                .data
                .iter()
                .map(|&p| match op {
                    "Neg" => -p,
                    "Abs" => p.abs(),
                    "Sign" => {
                        if p == 0.0 {
                            0.0
                        } else {
                            p.signum()
                        }
                    }
                    "Floor" => p.floor(),
                    "Ceil" => p.ceil(),
                    "Round" => p.round_ties_even(),
                    "Sqrt" => p.sqrt(),
                    _ => f64::from(u8::from(p == 0.0)),
                })
                .collect();
            Some(Values { data, int: v.int || op == "Not" })
        }
        "Where" => {
            let int = x.values(1)?.int && x.values(2)?.int;
            let data = elementwise(x, out, n, |a| Some(if a[0] != 0.0 { a[1] } else { a[2] }))?;
            Some(Values { data, int })
        }
        "ConstantOfShape" => {
            let (fill, int) = match x.node.attr("value") {
                Some(Attr::Tensor(t)) => {
                    let v = t.values.as_ref()?;
                    (*v.data.first()?, v.int)
                }
                _ => (0.0, false),
            };
            Some(Values { data: vec![fill; n], int })
        }
        "Range" => {
            let (start, delta) = (*x.values(0)?.data.first()?, *x.values(2)?.data.first()?);
            Some(Values { data: (0..n).map(|k| start + k as f64 * delta).collect(), int: x.values(0)?.int })
        }
        "Expand" => {
            let v = x.values(0)?;
            let [fill] = v.data[..] else { return None };
            Some(Values { data: vec![fill; n], int: v.int })
        }
        // Every axis reduced: the output has one element.
        "ReduceProd" | "ReduceSum" | "ReduceMax" | "ReduceMin" if n == 1 => {
            let v = x.values(0)?;
            let total = match op {
                "ReduceProd" => v.data.iter().product(),
                "ReduceSum" => v.data.iter().sum(),
                "ReduceMax" => v.data.iter().copied().reduce(f64::max)?,
                _ => v.data.iter().copied().reduce(f64::min)?,
            };
            Some(Values { data: vec![total], int: v.int })
        }
        _ => None,
    }
}

/// `f` over the inputs' elements, for inputs shaped like `out` or holding a
/// single element (the broadcasts shape arithmetic uses).
fn elementwise(x: &Ins, out: &Shape, n: usize, f: impl Fn(&[f64]) -> Option<f64>) -> Option<Vec<f64>> {
    let operands: Vec<&Values> = (0..x.count()).map(|i| x.values(i)).collect::<Option<_>>()?;
    for (i, v) in operands.iter().enumerate() {
        if v.data.len() != 1 && x.shape(i)?.dims != out.dims {
            return None;
        }
    }
    let mut args = vec![0.0; operands.len()];
    (0..n)
        .map(|k| {
            for (a, v) in args.iter_mut().zip(&operands) {
                *a = if v.data.len() == 1 { v.data[0] } else { v.data[k] };
            }
            f(&args)
        })
        .collect()
}

/// `Conv` / `ConvTranspose` output: `[N, out channels, spatial...]`.
fn conv(node: &Node, x: &Shape, w: &Shape) -> Option<Shape> {
    let spatial = x.dims.len().checked_sub(2)?;
    if w.dims.len() != spatial + 2 {
        return None;
    }
    let attr = |name: &str, default: i64| -> Vec<i64> { node.ints(name).map_or_else(|| vec![default; spatial], <[i64]>::to_vec) };
    let kernel = node.ints("kernel_shape").map_or_else(|| w.dims[2..].to_vec(), <[i64]>::to_vec);
    let (strides, dilations) = (attr("strides", 1), attr("dilations", 1));
    let pads = node.ints("pads").map_or_else(|| vec![0; 2 * spatial], <[i64]>::to_vec);
    if kernel.len() != spatial || strides.len() != spatial || dilations.len() != spatial || pads.len() != 2 * spatial {
        return None;
    }
    let same = node.str("auto_pad").is_some_and(|p| p.starts_with("SAME"));
    let valid = node.str("auto_pad") == Some("VALID");
    let pad = |i: usize| if valid { 0 } else { pads[i] + pads[i + spatial] };
    let group = node.int("group").unwrap_or(1);
    let mut dims = vec![x.dims[0]];
    if node.op == "Conv" {
        dims.push(w.dims[0]);
        for i in 0..spatial {
            let span = (kernel[i] - 1) * dilations[i] + 1;
            let len = x.dims[i + 2];
            dims.push(if same { (len + strides[i] - 1) / strides[i] } else { (len + pad(i) - span) / strides[i] + 1 });
        }
    } else {
        dims.push(w.dims[1] * group);
        let output_padding = attr("output_padding", 0);
        match node.ints("output_shape") {
            Some(shape) if shape.len() == spatial => dims.extend_from_slice(shape),
            _ => {
                for i in 0..spatial {
                    let span = (kernel[i] - 1) * dilations[i] + 1;
                    let len = x.dims[i + 2];
                    dims.push(if same {
                        len * strides[i]
                    } else {
                        strides[i] * (len - 1) + output_padding.get(i).copied().unwrap_or(0) + span - pad(i)
                    });
                }
            }
        }
    }
    dims.iter().all(|&d| d > 0).then_some(Shape { dims, elem: x.elem })
}

/// Bytes per element of an ONNX `TensorProto.DataType`.
fn elem_size(data_type: u64) -> u64 {
    match data_type {
        2 | 3 | 9 => 1,        // uint8, int8, bool
        4 | 5 | 10 | 16 => 2,  // uint16, int16, float16, bfloat16
        7 | 11 | 13 | 14 => 8, // int64, double, uint64, complex64
        15 => 16,              // complex128
        _ => 4,                // float, int32, uint32
    }
}

// ---------------------------------------------------------------- protobuf

/// A field's payload: scalars by value, length-delimited fields by their end offset.
#[derive(Clone, Copy)]
enum Field {
    Varint(u64),
    Fixed32(u32),
    Len(u64),
}

struct Src {
    r: BufReader<File>,
    pos: u64,
}

impl Src {
    fn read<const N: usize>(&mut self) -> Result<[u8; N]> {
        let mut b = [0u8; N];
        self.r.read_exact(&mut b)?;
        self.pos += N as u64;
        Ok(b)
    }

    fn varint(&mut self) -> Result<u64> {
        let mut v = 0u64;
        for shift in (0..64).step_by(7) {
            let [b] = self.read()?;
            v |= u64::from(b & 0x7f) << shift;
            if b & 0x80 == 0 {
                return Ok(v);
            }
        }
        bail!("malformed varint at byte {}", self.pos)
    }

    fn seek_to(&mut self, end: u64) -> Result<()> {
        ensure!(end >= self.pos, "field overruns its message at byte {}", self.pos);
        self.r.seek_relative((end - self.pos) as i64)?;
        self.pos = end;
        Ok(())
    }

    fn bytes(&mut self, end: u64) -> Result<Vec<u8>> {
        let n = end.checked_sub(self.pos).context("field overruns its message")?;
        ensure!(n <= 1 << 20, "field of {n} bytes at byte {}", self.pos);
        let mut b = vec![0u8; n as usize];
        self.r.read_exact(&mut b)?;
        self.pos = end;
        Ok(b)
    }

    fn string(&mut self, end: u64) -> Result<String> {
        String::from_utf8(self.bytes(end)?).context("string is not UTF-8")
    }

    /// `f` is a length-delimited field of at most `bytes` bytes, or a scalar.
    fn small(&self, f: Field, bytes: usize) -> bool {
        match f {
            Field::Len(end) => end - self.pos <= bytes as u64,
            _ => true,
        }
    }

    /// Repeated varint integers, packed (one length-delimited field) or not.
    fn ints(&mut self, f: Field, out: &mut Vec<i64>) -> Result<()> {
        match f {
            Field::Varint(v) => out.push(v as i64),
            Field::Len(end) => {
                while self.pos < end {
                    out.push(self.varint()? as i64);
                }
            }
            _ => {}
        }
        Ok(())
    }

    /// Repeated 32-bit floats, packed or not.
    fn floats(&mut self, f: Field, out: &mut Vec<f64>) -> Result<()> {
        match f {
            Field::Fixed32(v) => out.push(f64::from(f32::from_bits(v))),
            Field::Len(end) => {
                while self.pos + 4 <= end {
                    out.push(f64::from(f32::from_le_bytes(self.read()?)));
                }
            }
            _ => {}
        }
        Ok(())
    }

    /// Calls `field(src, number, payload)` for every field of the message
    /// ending at `end`; the unread rest of a length-delimited field is skipped.
    fn message(&mut self, end: u64, mut field: impl FnMut(&mut Self, u32, Field) -> Result<()>) -> Result<()> {
        while self.pos < end {
            let key = self.varint()?;
            let number = (key >> 3) as u32;
            match key & 7 {
                0 => {
                    let v = self.varint()?;
                    field(self, number, Field::Varint(v))?;
                }
                1 => self.seek_to(self.pos + 8)?,
                2 => {
                    let len = self.varint()?;
                    let end = self.pos.checked_add(len).context("field length overflows")?;
                    field(self, number, Field::Len(end))?;
                    self.seek_to(end)?;
                }
                5 => {
                    let v = u32::from_le_bytes(self.read()?);
                    field(self, number, Field::Fixed32(v))?;
                }
                w => bail!("unsupported protobuf wire type {w} at byte {}", self.pos),
            }
        }
        ensure!(self.pos == end, "message overruns its length at byte {}", self.pos);
        Ok(())
    }
}

fn parse_graph(s: &mut Src, end: u64) -> Result<Graph> {
    let mut g = Graph::default();
    s.message(end, |s, n, f| {
        match (n, f) {
            (1, Field::Len(e)) => g.nodes.push(parse_node(s, e)?),
            (5, Field::Len(e)) => {
                let (name, tensor) = parse_tensor(s, e)?;
                g.weights.insert(name, tensor);
            }
            (11, Field::Len(e)) => g.inputs.push(parse_value_info(s, e)?),
            (12, Field::Len(e)) => g.outputs.push(parse_value_info(s, e)?),
            _ => {}
        }
        Ok(())
    })?;
    Ok(g)
}

fn parse_node(s: &mut Src, end: u64) -> Result<Node> {
    let mut node = Node::default();
    s.message(end, |s, n, f| {
        match (n, f) {
            (1, Field::Len(e)) => node.inputs.push(s.string(e)?),
            (2, Field::Len(e)) => node.outputs.push(s.string(e)?),
            (4, Field::Len(e)) => node.op = s.string(e)?,
            (5, Field::Len(e)) => node.attrs.push(parse_attr(s, e)?),
            _ => {}
        }
        Ok(())
    })?;
    Ok(node)
}

fn parse_attr(s: &mut Src, end: u64) -> Result<(String, Attr)> {
    let (mut name, mut attr, mut ints, mut floats) = (String::new(), Attr::Other, Vec::new(), Vec::new());
    s.message(end, |s, n, f| {
        match (n, f) {
            (1, Field::Len(e)) => name = s.string(e)?,
            (2, Field::Fixed32(v)) => attr = Attr::Float(f32::from_bits(v)),
            (3, Field::Varint(v)) => attr = Attr::Int(v as i64),
            (4, Field::Len(e)) => attr = Attr::Str(s.string(e)?),
            (5, Field::Len(e)) => attr = Attr::Tensor(parse_tensor(s, e)?.1),
            (7, f) if s.small(f, 4 * MAX_VALUES) => s.floats(f, &mut floats)?,
            (8, f) => s.ints(f, &mut ints)?,
            _ => {}
        }
        Ok(())
    })?;
    if !ints.is_empty() {
        attr = Attr::Ints(ints);
    } else if !floats.is_empty() {
        attr = Attr::Floats(floats);
    }
    Ok((name, attr))
}

/// A tensor's name, shape and, when it has at most [`MAX_VALUES`] float,
/// int32, int64, bool or double elements, its values. Other data is seeked over.
fn parse_tensor(s: &mut Src, end: u64) -> Result<(String, Tensor)> {
    let (mut name, mut dims, mut data_type) = (String::new(), Vec::new(), 1);
    let (mut raw, mut typed) = (None, Vec::new());
    s.message(end, |s, n, f| {
        match (n, f) {
            (1, f) => s.ints(f, &mut dims)?,
            (2, Field::Varint(v)) => data_type = v,
            // float_data
            (4, f) if typed.len() <= MAX_VALUES && s.small(f, 4 * MAX_VALUES) => s.floats(f, &mut typed)?,
            // int32_data (also bool), int64_data
            (5 | 7, f) if typed.len() <= MAX_VALUES && s.small(f, 10 * MAX_VALUES) => {
                let mut v = Vec::new();
                s.ints(f, &mut v)?;
                typed.extend(v.iter().map(|&i| i as f64));
            }
            (8, Field::Len(e)) => name = s.string(e)?,
            (9, Field::Len(e)) if s.small(f, 8 * MAX_VALUES) => raw = Some(s.bytes(e)?),
            _ => {}
        }
        Ok(())
    })?;
    let shape = Shape { dims, elem: elem_size(data_type) };
    let values = small_values(&shape, data_type, raw, typed);
    Ok((name, Tensor { shape, values }))
}

fn small_values(shape: &Shape, data_type: u64, raw: Option<Vec<u8>>, typed: Vec<f64>) -> Option<Values> {
    let n = shape.numel().filter(|&n| n <= MAX_VALUES)?;
    let int = match data_type {
        6 | 7 | 9 => true,
        1 | 11 => false,
        _ => return None,
    };
    let data: Vec<f64> = match raw {
        Some(b) => match data_type {
            1 => b.as_chunks::<4>().0.iter().map(|c| f64::from(f32::from_le_bytes(*c))).collect(),
            6 => b.as_chunks::<4>().0.iter().map(|c| f64::from(i32::from_le_bytes(*c))).collect(),
            7 => b.as_chunks::<8>().0.iter().map(|c| i64::from_le_bytes(*c) as f64).collect(),
            11 => b.as_chunks::<8>().0.iter().map(|c| f64::from_le_bytes(*c)).collect(),
            _ => b.iter().map(|&v| f64::from(u8::from(v != 0))).collect(),
        },
        None => typed,
    };
    (data.len() == n).then_some(Values { data, int })
}

fn parse_value_info(s: &mut Src, end: u64) -> Result<Declared> {
    let mut d = Declared { name: String::new(), dims: Vec::new(), elem: 4 };
    s.message(end, |s, n, f| {
        match (n, f) {
            (1, Field::Len(e)) => d.name = s.string(e)?,
            // TypeProto.tensor_type
            (2, Field::Len(e)) => s.message(e, |s, n, f| {
                if let (1, Field::Len(e)) = (n, f) {
                    s.message(e, |s, n, f| {
                        match (n, f) {
                            (1, Field::Varint(v)) => d.elem = elem_size(v),
                            // TensorShapeProto.dim
                            (2, Field::Len(e)) => s.message(e, |s, n, f| {
                                if let (1, Field::Len(e)) = (n, f) {
                                    let mut dim = Dim::Unknown;
                                    s.message(e, |s, n, f| {
                                        match (n, f) {
                                            (1, Field::Varint(v)) => dim = Dim::Value(v as i64),
                                            (2, Field::Len(e)) => dim = Dim::Param(s.string(e)?),
                                            _ => {}
                                        }
                                        Ok(())
                                    })?;
                                    d.dims.push(dim);
                                }
                                Ok(())
                            })?,
                            _ => {}
                        }
                        Ok(())
                    })?;
                }
                Ok(())
            })?,
            _ => {}
        }
        Ok(())
    })?;
    Ok(d)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Minimal protobuf writer for test graphs.
    fn varint(out: &mut Vec<u8>, mut v: u64) {
        while v >= 0x80 {
            out.push((v as u8) | 0x80);
            v >>= 7;
        }
        out.push(v as u8);
    }
    fn len_field(out: &mut Vec<u8>, n: u32, body: &[u8]) {
        varint(out, u64::from(n) << 3 | 2);
        varint(out, body.len() as u64);
        out.extend_from_slice(body);
    }
    fn int_field(out: &mut Vec<u8>, n: u32, v: u64) {
        varint(out, u64::from(n) << 3);
        varint(out, v);
    }
    fn value_info(name: &str, dims: &[Result<i64, &str>]) -> Vec<u8> {
        let mut shape = Vec::new();
        for d in dims {
            let mut dim = Vec::new();
            match d {
                Ok(v) => int_field(&mut dim, 1, *v as u64),
                Err(p) => len_field(&mut dim, 2, p.as_bytes()),
            }
            len_field(&mut shape, 1, &dim);
        }
        let mut tensor = Vec::new();
        int_field(&mut tensor, 1, 1);
        len_field(&mut tensor, 2, &shape);
        let mut ty = Vec::new();
        len_field(&mut ty, 1, &tensor);
        let mut vi = Vec::new();
        len_field(&mut vi, 1, name.as_bytes());
        len_field(&mut vi, 2, &ty);
        vi
    }
    /// An int64 tensor (`TensorProto`) with raw data; `data` may be empty for a shape-only weight.
    fn int64_tensor(name: &str, dims: &[i64], data: &[i64]) -> Vec<u8> {
        let mut t = Vec::new();
        let mut packed = Vec::new();
        dims.iter().for_each(|&d| varint(&mut packed, d as u64));
        len_field(&mut t, 1, &packed);
        int_field(&mut t, 2, 7);
        len_field(&mut t, 8, name.as_bytes());
        len_field(&mut t, 9, &data.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>());
        t
    }
    /// A float tensor of `dims` with `bytes` bytes of raw data to seek over.
    fn float_tensor(name: &str, dims: &[i64], bytes: usize) -> Vec<u8> {
        let mut t = Vec::new();
        let mut packed = Vec::new();
        dims.iter().for_each(|&d| varint(&mut packed, d as u64));
        len_field(&mut t, 1, &packed);
        int_field(&mut t, 2, 1);
        len_field(&mut t, 8, name.as_bytes());
        len_field(&mut t, 9, &vec![0u8; bytes]);
        t
    }
    fn ints_attr(name: &str, ints: &[i64]) -> Vec<u8> {
        let mut a = Vec::new();
        len_field(&mut a, 1, name.as_bytes());
        let mut packed = Vec::new();
        ints.iter().for_each(|&v| varint(&mut packed, v as u64));
        len_field(&mut a, 8, &packed);
        a
    }
    fn int_attr(name: &str, v: i64) -> Vec<u8> {
        let mut a = Vec::new();
        len_field(&mut a, 1, name.as_bytes());
        int_field(&mut a, 3, v as u64);
        a
    }
    fn str_attr(name: &str, v: &str) -> Vec<u8> {
        let mut a = Vec::new();
        len_field(&mut a, 1, name.as_bytes());
        len_field(&mut a, 4, v.as_bytes());
        a
    }
    fn tensor_attr(name: &str, tensor: &[u8]) -> Vec<u8> {
        let mut a = Vec::new();
        len_field(&mut a, 1, name.as_bytes());
        len_field(&mut a, 5, tensor);
        a
    }
    fn node(op: &str, inputs: &[&str], outputs: &[&str], attrs: &[Vec<u8>]) -> Vec<u8> {
        let mut n = Vec::new();
        for i in inputs {
            len_field(&mut n, 1, i.as_bytes());
        }
        for o in outputs {
            len_field(&mut n, 2, o.as_bytes());
        }
        len_field(&mut n, 4, op.as_bytes());
        for a in attrs {
            len_field(&mut n, 5, a);
        }
        n
    }
    /// Writes a model of `nodes`, initializers `weights`, graph inputs and outputs, and reads it back.
    fn graph(test: &str, nodes: &[Vec<u8>], weights: &[Vec<u8>], inputs: &[Vec<u8>], outputs: &[Vec<u8>]) -> Graph {
        let mut graph = Vec::new();
        nodes.iter().for_each(|n| len_field(&mut graph, 1, n));
        weights.iter().for_each(|w| len_field(&mut graph, 5, w));
        inputs.iter().for_each(|i| len_field(&mut graph, 11, i));
        outputs.iter().for_each(|o| len_field(&mut graph, 12, o));
        let mut model = Vec::new();
        int_field(&mut model, 1, 8);
        len_field(&mut model, 7, &graph);
        let path = std::env::temp_dir().join(format!("yojin_memory_{test}_{}.onnx", std::process::id()));
        std::fs::write(&path, model).unwrap();
        let g = Graph::read(&path);
        std::fs::remove_file(&path).unwrap();
        g.unwrap()
    }
    /// The inferred dims of `name`.
    fn dims_of(g: &Graph, pins: &[(&str, i64)], name: &str) -> Option<Vec<i64>> {
        g.known(pins).unwrap().1.get(name).map(|t| t.shape.dims.clone())
    }

    #[test]
    fn walks_a_small_graph() {
        // x [batch, 4, 8, 8] -> Conv(6, 3x3, pad 1) -> Relu -> Mul(conv) -> Transpose -> y,
        // with 1 KB of weight data to seek over.
        let g = graph(
            "walk",
            &[
                node("Conv", &["x", "w"], &["c"], &[ints_attr("pads", &[1, 1, 1, 1])]),
                node("Relu", &["c"], &["r"], &[]),
                node("Mul", &["r", "c"], &["m"], &[]),
                node("Transpose", &["m"], &["y"], &[ints_attr("perm", &[0, 1, 3, 2])]),
            ],
            &[float_tensor("w", &[6, 4, 3, 3], 1024)],
            &[value_info("x", &[Err("batch"), Ok(4), Ok(8), Ok(8)])],
            &[value_info("y", &[Err("batch"), Ok(6), Ok(8), Ok(8)])],
        );
        // x 2*4*64*4 = 2048 B, c/r/m/y 2*6*64*4 = 3072 B each. Live: x; +c (x freed);
        // +r; +m (r, c freed); +y (m freed): the peak is x + c = 5120, then c + r + m = 9216.
        assert_eq!(g.peak_live(&[("batch", 2)]).unwrap(), 9216);
        assert!(g.peak_live(&[]).is_err(), "a free input dimension must be pinned");
    }

    #[test]
    fn conv_shapes() {
        let x = Shape { dims: vec![1, 48, 256, 2048], elem: 4 };
        let w = Shape { dims: vec![96, 48, 2, 2], elem: 4 };
        let down = Node { op: "Conv".into(), attrs: vec![("strides".into(), Attr::Ints(vec![2, 2]))], ..Node::default() };
        assert_eq!(conv(&down, &x, &w).unwrap().dims, [1, 96, 128, 1024]);
        let y = Shape { dims: vec![1, 96, 128, 1024], elem: 4 };
        let wt = Shape { dims: vec![96, 48, 2, 2], elem: 4 };
        let up = Node { op: "ConvTranspose".into(), attrs: vec![("strides".into(), Attr::Ints(vec![2, 2]))], ..Node::default() };
        assert_eq!(conv(&up, &y, &wt).unwrap().dims, [1, 48, 256, 2048]);
    }

    #[test]
    fn reshape_from_a_constant_shape() {
        // [0, -1, 2]: 0 keeps x's dim 0, -1 takes the rest.
        let g = graph(
            "reshape",
            &[
                node("Constant", &[], &["shape"], &[tensor_attr("value", &int64_tensor("", &[3], &[0, -1, 2]))]),
                node("Reshape", &["x", "shape"], &["y"], &[]),
            ],
            &[],
            &[value_info("x", &[Ok(2), Ok(3), Ok(4)])],
            &[],
        );
        assert_eq!(dims_of(&g, &[], "y").unwrap(), [2, 6, 2]);
    }

    #[test]
    fn shape_arithmetic_feeds_reshape() {
        // Reshape(x, Concat(Unsqueeze(Gather(Shape(x), 0)), [-1])) flattens all but the batch.
        let g = graph(
            "chain",
            &[
                node("Shape", &["x"], &["s"], &[]),
                node("Gather", &["s", "zero"], &["b"], &[int_attr("axis", 0)]),
                node("Unsqueeze", &["b", "axes"], &["bu"], &[]),
                node("Concat", &["bu", "minus_one"], &["target"], &[int_attr("axis", 0)]),
                node("Reshape", &["x", "target"], &["y"], &[]),
            ],
            &[int64_tensor("zero", &[], &[0]), int64_tensor("axes", &[1], &[0]), int64_tensor("minus_one", &[1], &[-1])],
            &[value_info("x", &[Err("batch"), Ok(6), Ok(4)])],
            &[],
        );
        let known = g.known(&[("batch", 3)]).unwrap().1;
        assert_eq!(known["target"].values.as_ref().unwrap().data, [3.0, -1.0]);
        assert_eq!(known["y"].shape.dims, [3, 24]);
    }

    #[test]
    fn split_into_three() {
        let g = graph(
            "split",
            &[
                node("Split", &["x"], &["a", "b", "c"], &[int_attr("axis", 1)]),
                node("Split", &["x", "sizes"], &["d", "e", "f"], &[int_attr("axis", -1)]),
            ],
            &[int64_tensor("sizes", &[3], &[2, 3, 4])],
            &[value_info("x", &[Ok(2), Ok(9)])],
            &[],
        );
        for (name, dims) in [("a", [2, 3]), ("b", [2, 3]), ("c", [2, 3]), ("d", [2, 2]), ("e", [2, 3]), ("f", [2, 4])] {
            assert_eq!(dims_of(&g, &[], name).unwrap(), dims, "{name}");
        }
    }

    #[test]
    fn slice_with_negative_ends() {
        let g = graph(
            "slice",
            &[
                // x[:, 1:-1]
                node("Slice", &["x", "one", "minus_one", "axis1"], &["inner"], &[]),
                // x[::-1] (end INT64_MIN: through index 0)
                node("Slice", &["x", "minus_one", "min", "axis0", "minus_one"], &["reversed"], &[]),
                // x[-3:] on axis 1
                node("Slice", &["x", "minus_three", "max", "axis1"], &["tail"], &[]),
            ],
            &[
                int64_tensor("one", &[1], &[1]),
                int64_tensor("minus_one", &[1], &[-1]),
                int64_tensor("minus_three", &[1], &[-3]),
                int64_tensor("min", &[1], &[i64::MIN]),
                int64_tensor("max", &[1], &[i64::MAX]),
                int64_tensor("axis0", &[1], &[0]),
                int64_tensor("axis1", &[1], &[1]),
            ],
            &[value_info("x", &[Ok(4), Ok(10)])],
            &[],
        );
        assert_eq!(dims_of(&g, &[], "inner").unwrap(), [4, 8]);
        assert_eq!(dims_of(&g, &[], "reversed").unwrap(), [4, 10]);
        assert_eq!(dims_of(&g, &[], "tail").unwrap(), [4, 3]);
    }

    #[test]
    fn gru_outputs() {
        let g = graph(
            "gru",
            &[node("GRU", &["x", "w", "r"], &["y", "y_h"], &[int_attr("hidden_size", 16), str_attr("direction", "bidirectional")])],
            &[float_tensor("w", &[2, 48, 8], 16), float_tensor("r", &[2, 48, 16], 16)],
            &[value_info("x", &[Err("seq"), Ok(2), Ok(8)])],
            &[],
        );
        assert_eq!(dims_of(&g, &[("seq", 5)], "y").unwrap(), [5, 2, 2, 16]);
        assert_eq!(dims_of(&g, &[("seq", 5)], "y_h").unwrap(), [2, 2, 16]);
    }

    /// Inferred fraction of node outputs per folder under `YOJIN_MODELS_DIR`
    /// (every free input dimension pinned to 1), with the operators left unresolved.
    #[test]
    #[ignore]
    fn coverage_on_models() {
        fn walk(dir: &Path, out: &mut Vec<std::path::PathBuf>) {
            for e in std::fs::read_dir(dir).unwrap().flatten() {
                let p = e.path();
                if p.is_dir() {
                    walk(&p, out);
                } else if p.extension().is_some_and(|x| x == "onnx") {
                    out.push(p);
                }
            }
        }
        let root = std::path::PathBuf::from(std::env::var("YOJIN_MODELS_DIR").expect("YOJIN_MODELS_DIR"));
        let mut files = Vec::new();
        walk(&root, &mut files);
        files.sort();
        let mut folders: std::collections::BTreeMap<String, (usize, usize)> = Default::default();
        let mut ops: std::collections::BTreeMap<String, usize> = Default::default();
        for f in &files {
            let g = Graph::read(f).unwrap();
            let params: Vec<String> = g
                .inputs
                .iter()
                .flat_map(|i| i.dims.iter())
                .filter_map(|d| if let Dim::Param(p) = d { Some(p.clone()) } else { None })
                .collect();
            let dims: Vec<(&str, i64)> = params.iter().map(|p| (p.as_str(), 1)).collect();
            let folder = f.parent().unwrap().file_name().unwrap().to_string_lossy().into_owned();
            match g.coverage(&dims) {
                Ok((found, total, missing)) => {
                    let e = folders.entry(folder).or_default();
                    e.0 += found;
                    e.1 += total;
                    for (op, n) in missing {
                        *ops.entry(op).or_default() += n;
                    }
                }
                Err(e) => println!("{}: {e:#}", f.display()),
            }
        }
        for (folder, (found, total)) in &folders {
            println!("{folder:48} {found:>7}/{total:<7} {:.1}%", 100.0 * *found as f64 / (*total).max(1) as f64);
        }
        let (k, t) = folders.values().fold((0, 0), |a, b| (a.0 + b.0, a.1 + b.1));
        println!("total {k}/{t} {:.1}%", 100.0 * k as f64 / t.max(1) as f64);
        println!("unresolved outputs by operator: {ops:?}");
    }
}
