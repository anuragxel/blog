---
layout: post
title: Tokens and Types for Decoding MapLightning
description: A Curious Case of an Implicit Type Mismatch.
---

We recently wrote a paper on [online vectorized HD map construction](https://arxiv.org/pdf/2610.01905), which is the problem of taking all the sensors (in our case, rigged cameras) on a vehicle and emitting the map elements (lanes, crosswalks, etc.) at runtime. MapLightning is both faster and more accurate than the bird's-eye-view (BEV)-based methods we compare against. I'll take a [type-based view]({% post_url 2026-09-12-transformer-projectors-vs-projections %}) to explain our work. This post is my perspective on the design intuition behind MapLightning, using token types to reason about its architectural choices.

This type-based (or more provocatively, functional) perspective is popular in the broader machine learning community. For example, [Neural Networks, Types, and Functional Programming](https://colah.github.io/posts/2015-09-NN-Types-FP/) popularized treating neural network representations as types and layers as functions between them. This post provides a working example in that vein to help fellow practitioners in Vision and Robotics reason about their architectural choices in day-to-day machine learning expeditions.

## An Architecture in Types

Thinking about token types helps us choose both the intermediate representations and the attention operations for learning these representations. I’m using types here to describe the information our learned tokens are supposed to represent.

We start with a bunch of image tokens from a backbone, one set per camera per timestep, so `List[Type[Image]]`. We want to end up with polylines representing individual HD map elements, so they are essentially `List[Tuple[Type[Polyline], Type[MapCategory]]]`. I'll omit the HD map element category for simplicity of explanation and just use `List[Type[Polyline]]`.

These HD map elements are very sparse while our multi-view imagery input is very dense, so there's room to be fast if we find the representational bottleneck (if any). It doesn't hurt that such a model would run on safety-critical systems (like a car or a truck), so it's good to make it as fast as possible while maintaining or even improving accuracy.

Our contribution: instead of using the more common `Type[BEV]` tokens as the intermediate representation, we adopt `Type[FlatMap]` tokens, or a flat map token representation. Unlike BEV tokens, these tokens don't have assigned locations on a grid.

## Removing the BEV grid inductive bias (a.k.a. fixing a type mismatch)

The usual architectures {% cite liao2025maptrv2 li2022bevformer philion2020lift %} use a bird's-eye-view grid for this intermediate. BEV is a natural choice for driving: a top-down view puts lanes, crosswalks, and vehicles into a shared spatial frame, much like a road map. 

Choosing `Type[BEV]` as the intermediate representation bakes this geometric structure into the architecture as an inductive bias. Simply put: the BEV representation assumes that the scene is a grid of cells on the ground plane and that each image feature belongs to a cell determined by its camera pose and depth. This grid thus forms an explicit coordinate-based representation of a map. This geometric inductive bias has two disadvantages for this task.

First, the output is of `Type[Polyline]`, which is sparse, while the intermediate `Type[BEV]` is a dense representation. If the output were `Type[OccupancyVoxel]` (3D space parameterized as voxels: a dense output), there might be an advantage to an intermediate `Type[BEV]`, but for sparse map outputs, that dense intermediate costs more than it helps. We are likely wasting tokens.

Second, why force the model to organize its features around a pose estimate that might be wrong? Tokens of `Type[BEV]` depend on pose in two ways. Lifting an image feature into its cell uses the camera pose information (the camera-to-ego extrinsics), which may drift. Stacking frames into the same grid uses the ego pose from the localization stack, which is often wrong when GPS is poor (say, on highways with no DGPS station nearby or in places with high multipath error). 

Our strategy is to let the architecture implicitly learn these relationships. For example, instead of providing pose input, we let the network learn the relationship between cameras and timesteps through learned position embeddings. 

The important choice is what we ask those tokens to represent and which tokens we allow to change while learning that representation. When we consider the `Type[FlatMap]`, we expect it to be a lot smaller than `Type[BEV]`. We can make this change because the output representation is a `List` of sparse `Type[Polyline]`. Geometry is still pretty important though: our predictions need to be in canonical coordinates (e.g., the current ego frame).

## The Choice of Operation Also Matters: Cross- or self-attention?

So we have a small set of learned tokens that need to become `Type[FlatMap]` by reading from `List[Type[Image]]`. There are two obvious ways to do this. The first is cross-attention, where the map tokens are queries and the image tokens are fixed keys and values. The second is self-attention over everything concatenated together.

It's not obvious but self-attention is the right operation here. It is more accurate than cross-attention, and cross-attention alone is actually a bit worse than the BEV grid.

Here's the mental model. `List[Type[Image]]` is not what we'd actually like to read from. Each camera's tokens have information about that camera's field of view and nothing about the others. I think we'd like them to become `Type[MultiViewImageRep]` by attending to each other. If the list of image tokens stays fixed, then the `Type[FlatMap]` tokens have to do the fusion and the summarizing at the same time. With self-attention, the job of the eventual `Type[FlatMap]` tokens is easier: summarize a representation whose tokens have already exchanged information.

Instead of learning only `List[Type[Image]] -> Type[FlatMap]`, we jointly learned `(List[Type[Image]], Type[FlatMap]) -> (Type[MultiViewImageRep], Type[FlatMap])`, where the input map tokens are learned queries and the output map tokens contain information about the scene. We then discarded the updated image tokens, `Type[MultiViewImageRep]`, and kept the map tokens for decoding. 

Another possibility would be to separate these two operations. We could have first created a mapping `List[Type[Image]] -> Type[MultiViewImageRep]` via self-attention and then used cross-attention to map `(Type[MultiViewImageRep], Type[FlatMap]) -> Type[FlatMap]`, letting the map queries read from the fused image representation. Our design combines image fusion and map-token updates in a shared self-attention stack, avoiding a separate fusion stage.

The rule of thumb: use cross-attention when the source tokens already represent what we wish to read from, and self-attention when the source tokens still need to exchange information among themselves. If memory is a constraint, say due to token count, only then move on to more specialized mechanisms.

## Reading out polylines

We can view the decoder design in the same light. After self-attention, `Type[FlatMap]` is what we want. Our output polylines are read off a map-like representation. This is a job for cross-attention, and it matches the pattern of decoding conceptual slots {% cite locatello2020object %}. In our case, we use learned queries that decode the polylines {% cite carion2020end %}, giving us `Type[FlatMap] -> List[Type[Polyline]]`.

## Why is MapLightning both fast and accurate?

Getting an architecture win that is both faster and more accurate is far more difficult than optimizing for one over the other. Self-attention and cross-attention have been optimized to death {% cite dao2022flashattention %}. The bigger win comes from having far fewer tokens to attend over, rather than from a specialized representation like BEV.

The takeaway is: combining fast primitives with fewer, more flexible intermediate representations gives us a model architecture that is both faster and more accurate.

## Isn't this obvious?

In hindsight, sure. BEV is a natural representation for driving, so it is easy to carry that choice into a task without questioning whether we need it. Thinking about the output as sparse polylines gave us a reason to reconsider the intermediate representation. The choice of operation between cross-attention and self-attention is also not obvious, because the immediate reaction of any practitioner (including us!) is to reach for cross-attention first.

The experiments show that *attention* to these details pays off in both the speed and accuracy of MapLightning. The type-based view is merely complementary to the actual rigor of the experimental work in the paper: it makes these choices easier to think about and easier to spot the next time we design architectures for vision and robotics tasks.

## Conclusion

We discussed the design principle for working with transformers and fixing implicit type mismatches and choosing the right operation. Thinking about what the tokens represent makes the architectural choices easier to reason about. I'd love to see someone give this treatment of types for intermediate representations a more formal foundation (and a nice library for everyone to use in day-to-day work). Projects like [DSPy](https://dspy.ai/), which introduced type signatures and contracts to LLM prompting, are inspirations for this direction.

## Further reading (for me too)

The type-based view presented in this blog is very informal. I'm providing a set of inspiring links that also serves as my own reading list:

- [Neural Networks, Types, and Functional Programming](https://colah.github.io/posts/2015-09-NN-Types-FP/) connects representations to types and neural architectures to functional programs.
- [Transformers for software engineers](https://blog.nelhage.com/post/transformers-for-software-engineers/) uses types and interfaces to explain transformer computation.
- [Probing the foundations of neural algorithmic reasoning](https://www.cl.cam.ac.uk/techreports/UCAM-CL-TR-990.pdf#page=54) introduces representation variables and typing rules for composing learned functions.
- [Categorical Deep Learning](https://arxiv.org/abs/2402.15332) takes a broader approach towards formalizing neural architectures and their structural constraints.

## References

{% bibliography --cited %}
