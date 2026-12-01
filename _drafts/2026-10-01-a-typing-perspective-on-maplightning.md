---
layout: post
title: Tokens and Types for Decoding MapLightning
description: A Curious Case of an Implicit ML Type Mismatch.
---

We recently wrote a paper on online vectorized HD map construction {% cite zheng2026maplightning %}, which is the problem of taking input from the sensors on a vehicle (in our case, a camera rig) and emitting map elements (lanes, crosswalks, etc.) at runtime. MapLightning is both faster and more accurate than the bird's-eye-view (BEV)-based methods we compare against. I'll take a type-based view to explain our work.

A type-based (or more provocatively, functional) perspective is popular in the broader machine learning community. For example, [Neural Networks, Types, and Functional Programming](https://colah.github.io/posts/2015-09-NN-Types-FP/) popularized treating neural network representations as types and layers as functions between them. This post provides a working example in that vein to help fellow practitioners in vision and robotics reason about their architectural choices in day-to-day machine learning expeditions.

## An ML Architecture in Types

Remember from our discussion about [transformers]({% post_url 2026-05-03-transformer-no-bottleneck %}) {% cite ghosh2026bottleneck %} that they won't die easily and are here to stay. So we need to think in terms of [projections]({% post_url 2026-09-12-transformer-projectors-vs-projections %}#projection-weights-vs-projections) {% cite ghosh2026projections %} (a.k.a. tokens) and what they represent semantically when designing transformer-like architectures. Thinking about semantic token types helps us choose both the intermediate representations and the operations, attention or otherwise, used to learn them. I’m using types here to describe the information our learned tokens are supposed to represent.

We start with a bunch of image tokens from a backbone, one set per camera per timestep, so `List[Type[Image]]`. For one timestep, we can spell this out as `List[Type[Image] for camera in cameras for token in camera.tokens]`. We want to end up with polylines representing individual HD map elements, so they are essentially `List[Tuple[Type[Polyline], Type[MapCategory]]]`. I'll omit the HD map element category for simplicity of explanation and just use `List[Type[Polyline]]`.

These HD map elements are very sparse, while our multi-view imagery input is very dense, so there's room to be fast if we find the representational bottleneck (if any). Such a model would run in safety-critical systems (like a car or a truck), so it's good to make it as fast as possible while maintaining or even improving accuracy.

Our contribution: instead of using the more common `Type[BEV]` tokens as the intermediate representation, we adopt `Type[FlatMap]` tokens, or a flat map token representation. Unlike BEV tokens, these tokens don't have assigned locations on a grid.

## Removing the BEV grid inductive bias (a.k.a. fixing an ML type mismatch)

The usual architectures {% cite liao2025maptrv2 li2022bevformer philion2020lift %} use a bird's-eye-view grid for this intermediate. BEV is a natural choice for driving: a top-down view puts lanes, crosswalks, and vehicles into a shared spatial frame, much like a road map. 

Choosing `List[Type[BEV] for cell in bev_grid.cells]` as the intermediate representation bakes this geometric structure into the architecture as an inductive bias. Simply put: the BEV representation assumes that the scene is a grid of $H \times W$ cells covering a chosen perception range on the ground plane and that each image feature belongs to a cell determined by its camera pose and depth. This grid thus forms an explicit coordinate-based representation of a map. This geometric inductive bias has two disadvantages for this task.

First, the output is of `List[Type[Polyline]]`, which is sparse, while the intermediate `List[Type[BEV]]` is a dense representation. If the output were `List[Type[OccupancyVoxel] for voxel in occupancy_grid.voxels]` (3D space parameterized as $H \times W \times Z$ voxels over a chosen perception range: a dense output), there might be an advantage to an intermediate `List[Type[BEV]]`, but for sparse map outputs, that dense intermediate costs more than it helps. We are likely wasting tokens.

Second, why force the model to organize its features around a pose estimate that might be wrong? Tokens of `Type[BEV]` depend on pose in two ways. Lifting an image feature into its cell uses the camera pose information (the camera-to-ego extrinsics), which may drift. Stacking frames into the same grid uses the ego pose from the localization stack, which is often wrong when GPS is poor (say, on highways with no DGPS station nearby or in places with high multipath error). 

Our strategy is to let the architecture implicitly learn these relationships. For example, instead of providing pose input, we let the network learn the relationship between cameras and timesteps through learned position embeddings. 

The important choice is what we ask those tokens to represent and which tokens we allow to change while learning that representation. We expect the `List[Type[FlatMap]]` representation to be a lot smaller than `List[Type[BEV]]`. We can make this change because the output representation is a `List` of sparse `Type[Polyline]`. Geometry is still pretty important, though.

Our predictions need to be in the current ego frame, and the supervision tells the network what those coordinates should be. But does every intermediate token need an assigned coordinate too? I think using BEV tokens as intermediates bundles these separate architectural decisions together. We can require geometric outputs while giving the intermediate representation more freedom.

## The Choice of Operation Also Matters: Cross- or self-attention?

{% include maplightning-attention.html %}

So we have a small set of learned tokens that need to become `List[Type[FlatMap]]` by reading from `List[Type[Image]]`. There are two obvious ways to do this. The first is cross-attention, where the map tokens are queries and the image tokens are fixed keys and values. The second is self-attention over everything concatenated together.

A reader might miss this, but self-attention is the right operation here. It is more accurate than cross-attention, and cross-attention alone is actually a bit worse than the BEV grid. You can read the paper {% cite zheng2026maplightning %} (Table 1) for a deep dive into the actual numbers, but self-attention gives around 10–18% higher performance than BEV or cross-attention in an apples-to-apples comparison.

Here's my mental model for what's going on. `List[Type[Image]]` is not what we'd actually like to read from. Each camera's tokens have information about that camera's field of view and nothing about the others. I think we'd like them to become `List[Type[MultiViewImageRep]]` by attending to each other. If the list of image tokens stays fixed (as it does in cross-attention), then the `Type[FlatMap]` tokens have to do the fusion and the summarizing at the same time. With self-attention, the job of the eventual `Type[FlatMap]` tokens is easier: summarize a representation whose tokens have already exchanged information.

Instead of learning only `List[Type[Image]] -> List[Type[FlatMap]]`, we jointly learn `(List[Type[Image]], List[Type[FlatMap]]) -> (List[Type[MultiViewImageRep]], List[Type[FlatMap]])`, where the input map tokens are learned queries and the output map tokens contain information about the scene. We then discard the updated image tokens, `List[Type[MultiViewImageRep]]`, and keep the map tokens for decoding.

Another possibility would be to separate these two operations. We could first create a mapping `List[Type[Image]] -> List[Type[MultiViewImageRep]]` via self-attention and then use cross-attention to map `(List[Type[MultiViewImageRep]], List[Type[FlatMap]]) -> List[Type[FlatMap]]`, letting the map queries read from the fused image representation. Our design combines image fusion and map-token updates in a shared self-attention stack, avoiding a separate fusion stage.

The rule of thumb: use cross-attention when the source tokens already represent what we wish to read from, and self-attention when the source tokens still need to exchange information among themselves. If memory is a constraint, say due to token count, only then move on to more specialized mechanisms.

## Reading out polylines

We can view the decoder design in the same light. After self-attention, `List[Type[FlatMap]]` is what we want. Our output polylines are read off a map-like representation. This is a job for cross-attention, and it matches the pattern of decoding conceptual slots {% cite locatello2020object %}. In our case, we use learned queries that decode the polylines {% cite carion2020end %}, giving us `List[Type[FlatMap]] -> List[Type[Polyline]]`.

## Why is MapLightning both fast and accurate?

Getting an architecture win that is both faster and more accurate is far more difficult than optimizing for one over the other. Self-attention and cross-attention have been optimized to death {% cite dao2022flashattention %}. The bigger win comes from having far fewer tokens to attend over, rather than from a specialized representation like BEV.

The rule of thumb: combining fast primitives with fewer tokens in a more flexible intermediate representation gives us a model architecture that is both faster and more accurate.

## Isn't this obvious?

In hindsight, sure. BEV is a natural and long-standing representation in driving architectures, so it is easy to carry that choice into a task without questioning whether we need it. Thinking about the output as sparse polylines gave us a reason to reconsider the intermediate representation. The experiments show that *attention* to these details pays off in both the speed and accuracy of MapLightning.

The choice between cross-attention and self-attention is not obvious. The immediate reaction of any practitioner (including us!) is to reach for cross-attention first: intuitively, the quadratic compute cost ($\mathcal{O}((M+N)^2)$) and memory demands of joint self-attention don't seem worth the prize (accuracy). Popular prior work {% cite jaegle2021perceiver %} and the way transformers are taught inadvertently reinforce that instinct: cross-attention is often presented as an operator that takes in $M$ query tokens and $N$ source tokens ($M < N$) and produces $M$ output tokens. That makes cross-attention feel like the default choice for token compression, before we've even asked what the source tokens represent or whether they need to exchange information.

If we wanted to extend this to an end-to-end driving architecture, we'd have to think about the other output types too. Mapping gives us `List[Type[Polyline]]`, but occupancy gives us `List[Type[OccupancyVoxel]]`, which is dense. The choice of intermediate representation is less obvious when it has to serve multiple and occasionally conflicting purposes. I think this is another place where the type-based view could be useful: figuring out what representations can be shared across tasks and what needs its own representation.

## Conclusion

I'd love to see someone give this treatment of types for intermediate representations a more formal foundation (and a nice library for everyone to use in day-to-day work). Typing tensors by their shapes {% cite ghosh2026jax %} helps move us from ML alchemy to ML that's easier to reason about, but I'd like tensor types to also capture what our tensors mean. Projects like [DSPy](https://dspy.ai/), which introduced type signatures and contracts to LLM prompting, are inspirations for this direction.

## Further reading (for me too)

The type-based view presented in this blog is very informal. I'm providing a set of inspiring links that also serves as my own reading list:

- [Neural Networks, Types, and Functional Programming](https://colah.github.io/posts/2015-09-NN-Types-FP/) connects representations to types and neural architectures to functional programs.
- [Transformers for software engineers](https://blog.nelhage.com/post/transformers-for-software-engineers/) uses types and interfaces to explain transformer computation.
- [Probing the foundations of neural algorithmic reasoning](https://www.cl.cam.ac.uk/techreports/UCAM-CL-TR-990.pdf#page=54) introduces representation variables and typing rules for composing learned functions.
- [Categorical Deep Learning](https://arxiv.org/abs/2402.15332) takes a broader approach towards formalizing neural architectures and their structural constraints.

## References

{% bibliography --cited %}
