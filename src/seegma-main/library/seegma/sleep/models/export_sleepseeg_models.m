function export_sleepseeg_models(modelsMatFile, outJsonFile)
% EXPORT_SLEEPSEEG_MODELS  One-time export of the pretrained SleepSEEG models
% to a portable JSON file readable by the Python port (no MATLAB needed after).
%
% The SleepSEEG_models.mat file contains, for each of 20 channel clusters,
% 4 pretrained CompactClassificationTree classifiers (Model_BEA / Model_EEA),
% plus the cluster-centre matrices GC_BEA / GC_EEA (20 x 24).
%
% A CompactClassificationTree does not expose its per-node class posteriors
% as a public property, so for every leaf we synthesise an input vector that
% follows the leaf's root-to-leaf path and call predict() to capture the exact
% score MATLAB would return. The export is therefore faithful by construction,
% and each leaf is verified (the node predict() lands on must be the intended
% leaf). Python then reproduces predict() by simply traversing the tree:
%   at a branch node, go left (child 1) if x(cutpredictor) < cutpoint, else
%   right (child 2); at a leaf, return the stored score row.
%
% Usage (run once, from MATLAB, with the SleepSEEG folder on the path):
%   export_sleepseeg_models('...\SleepSEEG_models.mat', ...
%                           '...\scoring\sleepseeg\models\sleepseeg_models.json')
%
% If called with no arguments, sensible defaults relative to this file are used.
%
% 2026 - companion to the Python port of SleepSEEG.

    if nargin < 1 || isempty(modelsMatFile)
        thisDir       = fileparts(mfilename('fullpath'));
        modelsMatFile = fullfile(thisDir, '..', '..', '..', ...
            'utilities', 'SleepSEEG', 'v2.2', 'SleepSEEG_models.mat');
    end
    if nargin < 2 || isempty(outJsonFile)
        thisDir     = fileparts(mfilename('fullpath'));
        outJsonFile = fullfile(thisDir, 'models', 'sleepseeg_models.json');
    end

    S = load(modelsMatFile, 'Model_EEA', 'Model_BEA', 'GC_EEA', 'GC_BEA');

    out = struct();
    out.source      = 'SleepSEEG_models.mat';
    out.nfeat       = 24;
    out.description = ['Portable export of SleepSEEG CompactClassificationTree ' ...
                       'models. cutpredictor is 1-based (0 = leaf).'];
    out.GC_BEA      = S.GC_BEA;
    out.GC_EEA      = S.GC_EEA;
    out.models_BEA  = export_model_grid(S.Model_BEA);
    out.models_EEA  = export_model_grid(S.Model_EEA);

    % jsonencode keeps full double precision here; write it out
    txt = jsonencode(out);
    fid = fopen(outJsonFile, 'w');
    if fid == -1
        error('Could not open %s for writing', outJsonFile);
    end
    fwrite(fid, txt, 'char');
    fclose(fid);
    fprintf('Wrote %s\n', outJsonFile);
end


function grid = export_model_grid(Model)
    [Ng, Nk] = size(Model);           % 20 x 4
    grid = cell(Ng, Nk);
    for gc = 1:Ng
        for k = 1:Nk
            grid{gc, k} = export_tree(Model{gc, k});
        end
    end
end


function T = export_tree(tree)
    children = tree.Children;          % N x 2, 0 = leaf
    cutpoint = tree.CutPoint(:);       % N x 1, NaN at leaves
    N        = size(children, 1);

    % Cut predictor index (1-based), 0 at leaves. Parse 'x<k>' predictor names.
    cutpred  = zeros(N, 1);
    cp       = tree.CutPredictor;      % cell array of char, '' at leaves
    for n = 1:N
        s = cp{n};
        if ~isempty(s)
            v = sscanf(s, 'x%d');
            if isempty(v)
                error('Unexpected CutPredictor name "%s" (expected x<k>)', s);
            end
            cutpred(n) = v;
        end
    end

    classNames = cellstr(string(tree.ClassNames));
    C          = numel(classNames);
    nfeat      = numel(tree.PredictorNames);   % number of input features (e.g. 24)
    leafMask   = (children(:,1) == 0) & (children(:,2) == 0);
    branchMask = ~leafMask;
    leafIdx    = find(leafMask);
    branchIdx  = find(branchMask);

    % Build one synthetic input row per leaf that follows its root->leaf path.
    X = zeros(numel(leafIdx), nfeat);
    for li = 1:numel(leafIdx)
        X(li, :) = synth_input_for_node(children, cutpred, cutpoint, leafIdx(li), nfeat);
    end

    % Capture exact predict() scores + landing node, then verify.
    nodescore = nan(N, C);
    if ~isempty(leafIdx)
        [~, score, node] = predict(tree, X);
        for li = 1:numel(leafIdx)
            if node(li) ~= leafIdx(li)
                error(['Leaf verification failed: synthesised input for leaf %d ' ...
                       'landed on node %d.'], leafIdx(li), node(li));
            end
            nodescore(leafIdx(li), :) = score(li, :);
        end
    end

    % Branch-node scores: when a split variable is missing (NaN) and there are no
    % surrogate splits, this MATLAB version STOPS at the branch node and returns
    % that node's class posterior. Capture it by reaching the node with a valid
    % path, then NaN-ing its split variable. Only store when predict confirms it
    % stopped at the node (node == b): a branch whose split predictor is also
    % tested by an ancestor can never be the FIRST NaN-blocked branch, so its
    % score is never needed by the Python traversal and is left NaN.
    for bi = 1:numel(branchIdx)
        b = branchIdx(bi);
        x = synth_input_for_node(children, cutpred, cutpoint, b, nfeat);
        x(cutpred(b)) = NaN;
        [~, score, node] = predict(tree, x);
        if isscalar(node) && node == b
            nodescore(b, :) = score;
        end
    end

    T = struct();
    T.children      = children;       % N x 2 (1-based, 0 = leaf)
    T.cutpredictor  = cutpred;        % N x 1 (1-based, 0 = leaf)
    T.cutpoint      = cutpoint;       % N x 1
    T.nodescore     = nodescore;      % N x C: leaf scores + branch "stop" scores
    T.classnames    = classNames;     % 1 x C
    T.nclasses      = C;
end


function x = synth_input_for_node(children, cutpred, cutpoint, target, nfeat)
    % Walk from root (node 1) to the target node, recording per-predictor
    % interval constraints, then pick a feasible value inside each interval.
    % Returns a row vector of length nfeat (unconstrained predictors -> 0).
    N   = size(children, 1);
    lo  = -inf(nfeat, 1);
    hi  =  inf(nfeat, 1);

    node = 1;
    guard = 0;
    while node ~= target
        guard = guard + 1;
        if guard > N + 1
            error('Path search exceeded tree size (cycle?) for node %d', target);
        end
        p = cutpred(node);
        c = cutpoint(node);
        left  = children(node, 1);
        right = children(node, 2);
        if node_is_under(children, left, target)
            % go left: x(p) < c
            hi(p) = min(hi(p), c);
            node  = left;
        else
            % go right: x(p) >= c
            lo(p) = max(lo(p), c);
            node  = right;
        end
    end

    x = zeros(1, numel(lo));
    for p = 1:numel(lo)
        if isinf(lo(p)) && isinf(hi(p))
            x(p) = 0;
        elseif isinf(lo(p))
            x(p) = hi(p) - 1;          % satisfies x < hi
        elseif isinf(hi(p))
            x(p) = lo(p) + 1;          % satisfies x >= lo
        else
            x(p) = (lo(p) + hi(p)) / 2; % strictly inside (lo, hi)
        end
    end
end


function tf = node_is_under(children, subroot, target)
    % True if `target` is in the subtree rooted at `subroot`.
    if subroot == 0
        tf = false; return;
    end
    stack = subroot;
    while ~isempty(stack)
        n     = stack(end);
        stack(end) = [];
        if n == target
            tf = true; return;
        end
        if n > 0
            stack(end+1) = children(n, 1); %#ok<AGROW>
            stack(end+1) = children(n, 2); %#ok<AGROW>
        end
    end
    tf = false;
end
