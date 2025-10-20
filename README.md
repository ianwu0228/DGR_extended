# Extended-DGR

My prompt for GPT:

what I want to do now is to build an extended-DGR by myself. the extended part is that the current DGR takes in netlist and pin location, and use machine learning method to decide which kind of routing shape within each two-pin net should be.
what i want to do is instead of giving specific pin's location, i will give some netlists, but the pin's position is not given exactly yet. Instead, for each pin in a net, i will give some feasible regions(rectangle), each pin in the net can be inside somewhere in one feasible region. So for example, if one net has three pins, then my input will be three feasible regions, and the extended-DGR should be able to create a set of candidate pins in the feasible region, each potential pin location has its own probability to be trained, so the extended-DGR will also train this variable to decide the exact(optimal) location for each pin within a net

---

### Ideas:

use `Monte Carlo sampling` for pin location combinations.

build a simple toy first
