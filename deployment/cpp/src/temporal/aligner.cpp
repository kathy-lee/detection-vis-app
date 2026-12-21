#include "temporal/aligner.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <utility>

namespace radar_detector::detail {

namespace {

// Backends reuse their output memory, so a kept value must not refer to it.
OwnedOutputs copy_of(const FrameOutputs& outputs) {
    OwnedOutputs owned;
    for (const auto& [name, view] : outputs) {
        owned.emplace(name, OwnedOutput{{view.values.begin(), view.values.end()}, view.shape});
    }
    return owned;
}

std::variant<OwnedOutputs, Postprocessed> kept(std::variant<FrameOutputs, Postprocessed>& value) {
    if (FrameOutputs* outputs = std::get_if<FrameOutputs>(&value)) {
        return copy_of(*outputs);
    }
    return std::move(std::get<Postprocessed>(value));
}

OwnedOutput& same_map(OwnedOutputs& sum, const std::string& name, const OutputView& view) {
    const auto found = sum.find(name);
    if (found == sum.end() || found->second.values.size() != view.values.size()) {
        throw std::logic_error("the calls on two windows gave different outputs for '" + name + "'");
    }
    return found->second;
}

}  // namespace

Aligner::Aligner(TemporalContract contract) : contract_(std::move(contract)) {}

void Aligner::reset(bool after_gap) {
    pending_.clear();
    last_end_.reset();
    after_gap_ = after_gap;
}

void Aligner::combine(Pending& pending, std::variant<FrameOutputs, Postprocessed>& value) const {
    const std::string how = contract_.combine.value_or("latest");
    if (how == "mean" || how == "max") {
        const FrameOutputs* outputs = std::get_if<FrameOutputs>(&value);
        OwnedOutputs* sum = std::get_if<OwnedOutputs>(&pending.value);
        if (outputs == nullptr || sum == nullptr) {
            throw std::logic_error("combine '" + how + "' works on output maps, not on detections");
        }
        for (const auto& [name, view] : *outputs) {
            std::vector<float>& into = same_map(*sum, name, view).values;
            if (how == "mean") {  // summed here, divided once at emission
                for (std::size_t i = 0; i < into.size(); ++i) {
                    into[i] += view.values[i];
                }
            } else {
                for (std::size_t i = 0; i < into.size(); ++i) {
                    into[i] = std::max(into[i], view.values[i]);
                }
            }
        }
    } else {  // latest
        pending.value = kept(value);
    }
    ++pending.n;
}

std::vector<Aligned> Aligner::add_call(std::int64_t end, PositionValues values) {
    const std::int64_t start = end - contract_.window + 1;
    for (PositionValue& entry : values) {
        const std::int64_t frame = start + entry.position;
        if (frame < 0) {
            continue;
        }
        const auto found = pending_.find(frame);
        if (found == pending_.end()) {
            pending_.emplace(frame, Pending{kept(entry.value), 1, std::max<std::int64_t>(start, 0), end});
        } else {
            Pending& pending = found->second;
            combine(pending, entry.value);
            pending.first_source = std::min(pending.first_source, std::max<std::int64_t>(start, 0));
            pending.last_source = std::max(pending.last_source, end);
        }
    }
    last_end_ = end;
    // the next call ends at end + stride; its lowest covered frame is the first not yet final
    return emit(end + contract_.stride - contract_.window + 1 + contract_.covers.front(), false);
}

std::vector<Aligned> Aligner::flush(bool at_gap) {
    std::vector<Aligned> out = emit(std::numeric_limits<std::int64_t>::max(), at_gap);
    reset();
    return out;
}

// Whether a call before the first one, in the same rhythm, would have covered
// this frame.
bool Aligner::missed_earlier_call(std::int64_t frame) const {
    const std::int64_t first_end = contract_.first_end();
    for (const int position : contract_.covers) {
        const std::int64_t end = frame + contract_.window - 1 - position;
        if (end < first_end && (first_end - end) % contract_.stride == 0) {
            return true;
        }
    }
    return false;
}

// Whether a call after the last one, in the same rhythm, would have covered
// this frame.
bool Aligner::missed_later_call(std::int64_t frame) const {
    if (!last_end_) {
        return false;
    }
    for (const int position : contract_.covers) {
        const std::int64_t end = frame + contract_.window - 1 - position;
        if (end > *last_end_ && (end - *last_end_) % contract_.stride == 0) {
            return true;
        }
    }
    return false;
}

std::vector<Aligned> Aligner::emit(std::int64_t below, bool at_gap) {
    std::vector<Aligned> out;
    const bool mean = contract_.combine && *contract_.combine == "mean";
    while (!pending_.empty() && pending_.begin()->first < below) {
        const std::int64_t frame = pending_.begin()->first;
        Pending pending = std::move(pending_.begin()->second);
        pending_.erase(pending_.begin());
        if (mean) {
            if (OwnedOutputs* sum = std::get_if<OwnedOutputs>(&pending.value)) {
                const float n = static_cast<float>(pending.n);
                for (auto& [name, output] : *sum) {
                    for (float& value : output.values) {
                        value /= n;
                    }
                }
            }
        }
        const bool partial = (after_gap_ && missed_earlier_call(frame)) ||
                             (at_gap && missed_later_call(frame));
        out.push_back(Aligned{frame, std::move(pending.value), pending.n, pending.first_source,
                              pending.last_source, partial});
    }
    return out;
}

}  // namespace radar_detector::detail
