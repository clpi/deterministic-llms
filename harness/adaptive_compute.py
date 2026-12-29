"""Deterministic inference-time adaptation over one versioned computation state.

Coordinates are integers, scoped directions are ordinary Frame effects, and
admissibility and comparison are independent of the proposal method. The
observer is a pure, explicitly supplied function, not a learned truth oracle.
The finite search never promotes a candidate that regresses the observed
lexicographic objective. No global neural optimality or safety claim follows.
"""
from dataclasses import dataclass, asdict, replace
from fractions import Fraction
from itertools import combinations
import hashlib
from activation_runtime import Frame, Session, WeightEdit, WeightFactor, decision
from computation_controls import Control
from parametric_activation import Plan, Rule, canonical, SCALE


def _ints(v):
    return type(v) is tuple and all(type(x) is int for x in v)


@dataclass(frozen=True)
class Axis:
    name: str
    lower: int
    upper: int
    effect: Frame

    def __post_init__(self):
        if (type(self.name) is not str or not self.name or
                not _ints((self.lower, self.upper)) or not -4096 <= self.lower <= self.upper <= 4096
                or type(self.effect) is not Frame):
            raise ValueError("invalid coordinate")


@dataclass(frozen=True)
class Constraint:
    coefficients: tuple[int, ...]
    lower: int
    upper: int

    def __post_init__(self):
        if not _ints(self.coefficients) or not _ints((self.lower, self.upper)) or self.lower > self.upper:
            raise ValueError("invalid linear constraint")


@dataclass(frozen=True)
class Atlas:
    """Exact lattice chart, optional simplex/equality and linear constraints.

    Effects are tick changes at coordinate SCALE, combined exactly and rounded
    once, ties-to-even, per authored selector. This is NOT a certificate of
    output behavior throughout the hull; actual admitted states are observed.
    """
    axes: tuple[Axis, ...]
    constraints: tuple[Constraint, ...] = ()
    origin: Frame = Frame()

    def __post_init__(self):
        if (type(self.axes) is not tuple or not 1 <= len(self.axes) <= 128
                or any(type(a) is not Axis for a in self.axes)
                or len({a.name for a in self.axes}) != len(self.axes)
                or type(self.constraints) is not tuple
                or any(type(c) is not Constraint or len(c.coefficients) != len(self.axes) for c in self.constraints)
                or type(self.origin) is not Frame):
            raise ValueError("invalid atlas")

    def admitted(self, z):
        return (_ints(z) and len(z) == len(self.axes)
                and all(a.lower <= x <= a.upper for a, x in zip(self.axes, z))
                and all(c.lower <= sum(k*x for k, x in zip(c.coefficients, z)) <= c.upper
                        for c in self.constraints))

    def record(self):
        return {"axes": [[a.name, a.lower, a.upper, a.effect.record()] for a in self.axes],
                "constraints": [[list(c.coefficients), c.lower, c.upper] for c in self.constraints],
                "origin": self.origin.record()}

    def frame(self, z):
        if not self.admitted(z):
            raise ValueError("coordinate outside atlas")
        # Explicit linear composition across all operator domains. Aggregate by
        # selector before rounding; no per-direction float or ordering error.
        a, w, c, f = {}, {}, {}, {}
        def add(frame, coefficient):
            for r in frame.activation.rules:
                key = (r.knob, r.layer, r.site, r.expert, r.channels)
                a[key] = a.get(key, 0) + coefficient*r.ticks
            for e in frame.weights:
                key = (e.name, e.index)
                w[key] = w.get(key, 0) + coefficient*e.ticks
            for r in frame.controls:
                key = (r.operator, r.layer)
                c[key] = c.get(key, 0) + coefficient*r.ticks
            for r in frame.factors:
                key=(r.name,r.left,r.right)
                f[key]=f.get(key,0)+coefficient*r.ticks
        add(self.origin, SCALE)
        for axis, x in zip(self.axes, z):
            if x:
                add(axis.effect, x)
        def rounded(value):
            return round(Fraction(value, SCALE))
        return Frame(Plan(tuple(Rule(k[0], rounded(v), *k[1:]) for k,v in a.items() if rounded(v))),
                     tuple(WeightEdit(*k, rounded(v)) for k,v in w.items() if rounded(v)),
                     tuple(Control(k[0], rounded(v), k[1]) for k,v in c.items() if rounded(v)),
                     tuple(WeightFactor(*k,rounded(v)) for k,v in f.items() if rounded(v)))

    def neighbors(self, z, step):
        """Single-coordinate and mass-preserving paired moves on constrained charts."""
        n = len(z)
        for i in range(n):
            for delta in (-step, step):
                q = list(z); q[i] += delta
                if self.admitted(tuple(q)):
                    yield tuple(q)
        if self.constraints:
            for i,j in combinations(range(n), 2):
                for delta in (-step, step):
                    q = list(z); q[i] += delta; q[j] -= delta
                    if self.admitted(tuple(q)):
                        yield tuple(q)


@dataclass(frozen=True)
class State:
    """Same coordinates at global/task/context/token/iteration scopes.
    Layer and operator scope are properties of a direction, not a new optimizer.
    """
    global_: tuple[int, ...]
    task: tuple[int, ...] = ()
    context: tuple[int, ...] = ()
    token: tuple[int, ...] = ()
    iteration: tuple[int, ...] = ()

    def realize(self):
        n = len(self.global_)
        levels = (self.global_, self.task, self.context, self.token, self.iteration)
        if not n or any(not _ints(x) or (x and len(x) != n) for x in levels):
            raise ValueError("invalid multiscale state")
        return tuple(sum(x[i] for x in levels if x) for i in range(n))

    def with_realized(self, z, level="iteration"):
        if not _ints(z) or len(z) != len(self.global_) or level not in ("global_", "task", "context", "token", "iteration"):
            raise ValueError("invalid state revision")
        from dataclasses import replace
        prior = getattr(self, level) or (0,)*len(z)
        current = self.realize()
        return replace(self, **{level: tuple(a+b-c for a,b,c in zip(prior,z,current))})


@dataclass(frozen=True)
class Observation:
    objective: tuple[int, ...]
    scores: tuple[int, ...]
    diagnostics: tuple[int, ...] = ()
    trajectory: tuple[int, ...] = ()

    def __post_init__(self):
        if (not _ints(self.objective) or not self.objective or not _ints(self.scores)
                or len(self.scores) < 2 or not _ints(self.diagnostics) or not _ints(self.trajectory)):
            raise ValueError("observer must return exact integer evidence")


def target_observer(target):
    """Teacher-forced next-token objective; never use unrevealed test labels."""
    def observe(scores):
        if type(target) is not int or not 0 <= target < len(scores):
            raise ValueError("invalid target")
        rival = max(s for i,s in enumerate(scores) if i != target)
        return Observation((int(decision(list(scores))["token"] != target),
                            max(0, 1+rival-scores[target])), scores)
    return observe


def pure_observer(oracle, objective_id):
    """Hard verifier on a deterministic token pick / integer scores.
    The caller owns oracle purity, identity, authority and semantic coverage.
    """
    if type(objective_id) is not str or not objective_id:
        raise ValueError("explicit objective identity required")
    def observe(scores):
        token = decision(list(scores))["token"]
        return Observation(oracle(token, scores), scores)
    observe.objective_id = objective_id
    return observe


class Counterfactual:
    """Candidate frames share a committed prefix and single-token layer graph.
    Failed candidates cannot mutate the source Session. Work is counted per
    actual evaluator execution, not per inferred FLOP or wall-clock speed.
    """
    def __init__(self, session, token, atlas, observer, objective_id, *, horizon=0, layer_observer=False):
        if (type(session) is not Session or type(atlas) is not Atlas or not callable(observer)
                or type(objective_id) is not str or not objective_id or type(horizon) is not int
                or not 0<=horizon<=64 or session.length+1+horizon>512
                or type(layer_observer) is not bool):
            raise ValueError("invalid adaptation problem")
        self.source, self.token, self.atlas = session.fork(), token, atlas
        self.observer, self.objective_id = observer, objective_id
        self.horizon=horizon
        self.layer_observer=layer_observer
        self.root = None
        self.trials = {}
        self.frame_trials = {}
        self.work = {"evaluated": 0, "layers": 0, "readouts": 0, "embeddings": 0}
        self.failures = {}

    def evaluate(self, z):
        if z in self.trials:
            return self.trials[z][0]
        if z in self.failures:
            return None
        # Invalid compiled frames are not neural observations; admission is
        # fail closed. Actual model/observer errors propagate instead of being
        # accepted as arbitrary bad scores.
        try:
            frame = self.atlas.frame(z)
            self.source._validate_frame(frame)
        except ValueError as exc:
            self.failures[z] = str(exc)
            return None
        key = canonical(frame.record())
        if key in self.frame_trials:
            self.trials[z] = self.frame_trials[key]
            return self.trials[z][0]
        if self.root is None:
            trial = self.source.fork()
            trial.append(self.token, frame)
            self.root = trial.fork()
        else:
            trial = self.root.fork()
            trial.revise(trial.length-1, trial.length, frame)
        self.work["evaluated"] += 1
        def account():
            for node, count in trial.stats["by_node"].items():
                for prefix, label in (("layer/", "layers"), ("step/", "readouts"), ("embed/", "embeddings")):
                    if node.startswith(prefix):
                        self.work[label] += count
        account()
        scores = tuple(trial.scores())
        tokens, rows = [], [scores]
        metrics=[trial.layer_metrics()] if self.layer_observer else []
        for _ in range(self.horizon):
            token = decision(list(scores))["token"]
            tokens.append(token)
            trial.append(token,frame)
            account()
            scores=tuple(trial.scores())
            rows.append(scores)
            if self.layer_observer:
                metrics.append(trial.layer_metrics())
        args=(tuple(tokens),tuple(rows)) if self.horizon else (scores,)
        if self.layer_observer:
            args+=(tuple(metrics) if self.horizon else metrics[0],)
        obs=self.observer(*args)
        if type(obs) is not Observation or obs.scores != scores:
            raise ValueError("observer did not bind actual scores")
        obs=replace(obs,trajectory=tuple(tokens))
        self.trials[z] = self.frame_trials[key] = (obs, trial)
        return obs

    def receipt_context(self):
        return {"model":self.source.model_id,
                "prefix":hashlib.sha256(canonical(self.source.snapshot()).encode()).hexdigest(),
                "objective":self.objective_id,"token":self.token,"horizon":self.horizon,
                "layer_observer":self.layer_observer}

    def accept(self, z):
        # Return a fork so the evaluator retains immutable counterfactuals.
        return self.trials[z][1].fork()


def _solve(matrix, rhs):
    """Exact rational elimination; deterministic pivot order, singular refusal."""
    n = len(rhs)
    rows = [[Fraction(v) for v in row] + [Fraction(b)] for row,b in zip(matrix,rhs)]
    if len(rows) != n or any(len(r) != n+1 for r in rows):
        raise ValueError("invalid linear system")
    for i in range(n):
        pivot = next((j for j in range(i,n) if rows[j][i]), None)
        if pivot is None:
            raise ValueError("singular system")
        rows[i], rows[pivot] = rows[pivot], rows[i]
        p = rows[i][i]; rows[i] = [x/p for x in rows[i]]
        for j in range(n):
            if j != i:
                p = rows[j][i]; rows[j] = [a-p*b for a,b in zip(rows[j],rows[i])]
    return tuple(row[-1] for row in rows)


@dataclass(frozen=True)
class LeastSquares:
    """Exact local ridge proposal. Rounding and general constraints make this
    a candidate, not proof of a globally optimal constrained neural objective.
    Rows and targets are caller-supplied integer local evidence.
    """
    rows: tuple
    targets: tuple
    ridge: int = 1

    def propose(self, atlas, center, observation):
        n = len(center)
        if (type(self.ridge) is not int or self.ridge <= 0 or not _ints(self.targets)
                or len(self.rows) != len(self.targets) or not self.rows
                or any(not _ints(r) or len(r) != n for r in self.rows)):
            raise ValueError("invalid local least squares")
        gram = [[sum(r[i]*r[j] for r in self.rows) + (self.ridge if i==j else 0)
                 for j in range(n)] for i in range(n)]
        rhs = [sum(r[i]*b for r,b in zip(self.rows,self.targets)) + self.ridge*center[i] for i in range(n)]
        yield tuple(min(a.upper,max(a.lower,round(x))) for a,x in zip(atlas.axes,_solve(gram,rhs)))


@dataclass(frozen=True)
class SimplexLeastSquares:
    """Exact continuous active-face solve for a small anchor simplex.

    The ridge objective is strictly convex; enumeration of every nonempty
    face (at most 255) and rational KKT solves finds its continuous optimum.
    Lattice rounding preserves total mass but is only a candidate for the
    discrete problem, and admission still requires the actual observer.
    """
    rows: tuple
    targets: tuple
    ridge: int = 1
    mass: int = SCALE

    def propose(self, atlas, center, observation):
        n=len(center)
        if (not 1<=n<=8 or type(self.ridge) is not int or self.ridge<=0
                or type(self.mass) is not int or self.mass<=0
                or not _ints(self.targets) or len(self.rows)!=len(self.targets) or not self.rows
                or any(not _ints(r) or len(r)!=n for r in self.rows)
                or any(a.lower!=0 or a.upper!=self.mass for a in atlas.axes)
                or atlas.constraints!=(Constraint((1,)*n,self.mass,self.mass),)):
            raise ValueError("exact simplex solver requires a declared small simplex")
        gram=[[sum(r[i]*r[j] for r in self.rows)+(self.ridge if i==j else 0)
               for j in range(n)] for i in range(n)]
        rhs=[sum(r[i]*t for r,t in zip(self.rows,self.targets))+self.ridge*center[i] for i in range(n)]
        best=None
        for k in range(1,n+1):
            for face in combinations(range(n),k):
                system=[[gram[i][j] for j in face]+[1] for i in face]+[[1]*k+[0]]
                solution=_solve(system,[rhs[i] for i in face]+[self.mass])
                if any(x<0 for x in solution[:-1]):
                    continue
                point=[Fraction(0)]*n
                for i,x in zip(face,solution[:-1]):
                    point[i]=x
                value=sum((sum(a*b for a,b in zip(row,point))-t)**2 for row,t in zip(self.rows,self.targets))
                value+=self.ridge*sum((a-b)**2 for a,b in zip(point,center))
                key=(value,tuple(point))
                if best is None or key<best:
                    best=key
        exact=best[1]
        integer=[x.numerator//x.denominator for x in exact]
        order=sorted(range(n), key=lambda i:(-(exact[i]-integer[i]),i))
        for i in order[:self.mass-sum(integer)]:
            integer[i]+=1
        yield tuple(integer)


@dataclass(frozen=True)
class Feedback:
    """Integer feedback proposal on observer diagnostics, with bounded actuators."""
    gains: tuple
    target: tuple

    def propose(self, atlas, center, observation):
        if (not _ints(self.target) or len(self.target)!=len(observation.diagnostics)
                or len(self.gains)!=len(center) or any(not _ints(r) or len(r)!=len(self.target) for r in self.gains)):
            raise ValueError("invalid feedback controller")
        error = tuple(t-x for t,x in zip(self.target,observation.diagnostics))
        yield tuple(min(a.upper,max(a.lower,z + round(Fraction(sum(g*e for g,e in zip(row,error)),SCALE))))
                    for a,z,row in zip(atlas.axes,center,self.gains))


@dataclass(frozen=True)
class Equilibrium:
    """Exact contraction certificate for a supplied affine relaxation, not
    for the neural network. Rounding can cause cycles, so proposal uses exact
    fixed point then rounds once. Box/linear constraints checked by admission.
    """
    matrix: tuple
    bias: tuple

    def propose(self, atlas, center, observation):
        n = len(center)
        if (not _ints(self.bias) or len(self.bias)!=n or len(self.matrix)!=n
                or any(not _ints(r) or len(r)!=n or sum(abs(x) for x in r)>=SCALE for r in self.matrix)):
            raise ValueError("affine map lacks strict infinity-norm contraction")
        matrix = [[(SCALE if i==j else 0)-v for j,v in enumerate(row)] for i,row in enumerate(self.matrix)]
        q = _solve(matrix,[SCALE*b for b in self.bias])
        yield tuple(round(x) for x in q)


@dataclass(frozen=True)
class Amortized:
    """A compact deterministic linear controller over integer diagnostics."""
    matrix: tuple
    bias: tuple

    def propose(self, atlas, center, observation):
        if (not _ints(self.bias) or len(self.bias)!=len(center) or len(self.matrix)!=len(center)
                or any(not _ints(r) or len(r)!=len(observation.diagnostics) for r in self.matrix)):
            raise ValueError("invalid amortized controller")
        yield tuple(min(a.upper,max(a.lower,b+round(Fraction(sum(w*x for w,x in zip(row, observation.diagnostics)),SCALE))))
                    for a,row,b in zip(atlas.axes,self.matrix,self.bias))


def fit_amortized(samples, ridge=1):
    """Fit a compact integer controller offline with exact rational ridge.
    Samples are (diagnostics, realized coordinate) pairs; caller separates
    training and held-out evidence. Prediction still passes live admission.
    """
    if (not samples or type(ridge) is not int or ridge<=0
            or any(type(s) is not tuple or len(s)!=2 or not all(_ints(x) for x in s) for s in samples)):
        raise ValueError("invalid controller fitting samples")
    d,n=len(samples[0][0]),len(samples[0][1])
    if not d or not n or d>128 or n>128 or any(len(x)!=d or len(y)!=n for x,y in samples):
        raise ValueError("inconsistent controller dimensions")
    rows=[(*x,SCALE) for x,y in samples]
    gram=[[sum(r[i]*r[j] for r in rows)+(ridge if i==j else 0)
           for j in range(d+1)] for i in range(d+1)]
    matrix=[]; bias=[]
    for k in range(n):
        rhs=[sum(r[i]*y[k]*SCALE for r,(_,y) in zip(rows,samples)) for i in range(d+1)]
        solution=_solve(gram,rhs)
        matrix.append(tuple(round(v) for v in solution[:-1]))
        bias.append(round(solution[-1]))
    return Amortized(tuple(matrix),tuple(bias))


@dataclass(frozen=True)
class Secant:
    """Fit a local response model from actual evaluated counterfactuals.
    All probes are charged by optimize; the proposed state must be evaluated.
    Uses the target diagnostic, not unrevealed future observations.
    """
    desired: tuple
    step: int = 16
    ridge: int = 1

    def propose_observed(self, atlas, center, observation, attempt):
        n = len(center)
        if (not _ints(self.desired) or len(self.desired)!=len(observation.diagnostics)
                or not _ints((self.step,self.ridge)) or self.step<=0 or self.ridge<=0):
            raise ValueError("invalid secant objective")
        if not self.desired:
            return
        rows = [[0]*n for _ in self.desired]
        for i,axis in enumerate(atlas.axes):
            direction = self.step if center[i]+self.step<=axis.upper else -self.step
            q = list(center); q[i]+=direction; q=tuple(q)
            if not atlas.admitted(q):
                continue
            obs = attempt(q,"secant/probe")
            if obs is None:
                continue
            if len(obs.diagnostics)!=len(self.desired):
                raise ValueError("diagnostic dimension changed")
            for j,(a,b) in enumerate(zip(obs.diagnostics,observation.diagnostics)):
                rows[j][i]=round(Fraction((a-b)*self.step,direction))
        targets = tuple((d-v)*self.step+sum(r[i]*center[i] for i in range(n))
                        for d,v,r in zip(self.desired,observation.diagnostics,rows))
        yield from LeastSquares(tuple(tuple(r) for r in rows),targets,self.ridge).propose(atlas,center,observation)


def optimize(problem, state, *, budget, scales=(64,16,4,1), proposals=(), level="iteration"):
    """Shared budget and admission for model-based and direct oracle proposals.
    A candidate is charged on attempt, even if invalid or cached. Determinism
    uses declared proposal order, strict objective improvement and canonical
    coordinate ties. Budget excludes observer-internal cost, which must be bounded
    independently. The baseline is charged, and budget exhaustion is explicit.
    """
    if (type(state) is not State or type(budget) is not int or budget<1
            or not _ints(scales) or any(x<=0 for x in scales)):
        raise ValueError("invalid optimization budget")
    if problem.trials or problem.failures:
        raise ValueError("optimization requires a fresh counterfactual")
    z = state.realize()
    baseline_z=z
    if not problem.atlas.admitted(z):
        raise ValueError("baseline outside atlas")
    attempts = []
    seen = set()
    def attempt(q, method):
        if len(attempts)>=budget or q in seen:
            return None
        seen.add(q)
        obs = problem.evaluate(q) if problem.atlas.admitted(q) else None
        attempts.append({"state": list(q), "method": method,
                         "objective": None if obs is None else list(obs.objective),
                         "scores": None if obs is None else list(obs.scores),
                         "diagnostics": None if obs is None else list(obs.diagnostics),
                         "trajectory": None if obs is None else list(obs.trajectory)})
        return obs
    start = attempt(z,"baseline")
    if start is None:
        raise ValueError("baseline frame invalid")
    best = start
    def consider(q, method):
        nonlocal z,best
        obs = attempt(q,method)
        if obs is None:
            return
        if len(obs.objective)!=len(start.objective):
            raise ValueError("objective dimension changed")
        if (obs.objective, sum(abs(a-b) for a,b in zip(q,baseline_z)), q) < (
                best.objective,sum(abs(a-b) for a,b in zip(z,baseline_z)),z):
            z,best=q,obs
    # All proposal engines are optional and only produce candidates; none can
    # install a frame without the same observer and exact comparison.
    for proposer in proposals:
        if len(attempts)>=budget:
            break
        def probe(q, method):
            if q in seen:
                return problem.trials[q][0] if q in problem.trials else None
            consider(q,method)
            return problem.trials[q][0] if q in problem.trials else None
        candidates = (proposer.propose_problem(problem,z,best,probe) if hasattr(proposer,"propose_problem")
                      else proposer.propose_observed(problem.atlas,z,best,probe)
                      if isinstance(proposer,Secant) else proposer.propose(problem.atlas,z,best))
        for q in candidates:
            consider(q,type(proposer).__name__)
            if len(attempts)>=budget:
                break
    for step in scales:
        while len(attempts)<budget:
            origin=z
            for q in problem.atlas.neighbors(origin,step):
                consider(q,"pattern/"+str(step))
                if len(attempts)>=budget:
                    break
            if z==origin:
                break
        if len(attempts)>=budget:
            break
    result_state = state.with_realized(z,level)
    receipt = {"schema":"prlm.adaptive-compute.v1", **problem.receipt_context(),
               "atlas":problem.atlas.record(), "budget":budget, "attempts":attempts,
               "state":asdict(state), "level":level, "scales":list(scales),
               "proposals":[{"method":type(p).__name__,"parameters":asdict(p)} for p in proposals],
               "selected":list(z), "baseline":list(start.objective), "result":list(best.objective),
               "exhausted":len(attempts)==budget, "work":dict(problem.work)}
    return result_state, problem.accept(z), receipt


def generate(session, prompt, count, atlas, state, observer, objective_id, *,
             budget=8, proposals=(), scales=(64,16,4,1)):
    """Generate with a prospective adaptive state at each processed token."""
    if (not prompt or type(count) is not int or count<0):
        raise ValueError("invalid generation request")
    receipts = []
    tokens = list(prompt)
    trial = session
    for i in range(len(prompt)+count):
        if i>=len(prompt):
            tokens.append(trial.pick()["token"])
        problem = Counterfactual(trial,tokens[i],atlas,observer,objective_id)
        state,trial,receipt=optimize(problem,state,budget=budget,proposals=proposals,scales=scales)
        receipts.append(receipt)
    return tokens, state, trial, receipts


def verify_receipt(session, atlas, state, observer, receipt, *, proposals=(), scales=(64,16,4,1), level="iteration"):
    """Re-execute the declared search; never trust imported cache or scores.
    Caller supplies the original observer and proposal contract. Equality
    verifies replay on this backend, not correctness of the external oracle.
    """
    if type(receipt) is not dict or receipt.get("schema")!="prlm.adaptive-compute.v1":
        raise ValueError("invalid adaptation receipt")
    p = Counterfactual(session,receipt["token"],atlas,observer,receipt["objective"],horizon=receipt["horizon"],layer_observer=receipt["layer_observer"])
    _,_,actual = optimize(p,state,budget=receipt["budget"],proposals=proposals,scales=scales,level=level)
    if canonical(actual)!=canonical(receipt):
        raise ValueError("adaptation replay mismatch")
    return True
