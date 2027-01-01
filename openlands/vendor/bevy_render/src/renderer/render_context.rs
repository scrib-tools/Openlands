use crate::diagnostic::internal::DiagnosticsRecorder;
use crate::render_phase::TrackedRenderPass;
use crate::render_resource::{CommandEncoder, RenderPassDescriptor};
use crate::renderer::{wgpu_wrapper, RenderDevice};
use alloc::borrow::Cow;
use bevy_derive::{Deref, DerefMut};
use bevy_ecs::change_detection::Tick;
use bevy_ecs::component::ComponentId;
use bevy_ecs::prelude::*;
use bevy_ecs::query::{QueryData, QueryFilter, QueryState};
use bevy_ecs::system::{
    Deferred, SystemAccess, SystemBuffer, SystemMeta, SystemName, SystemParam,
    SystemParamValidationError,
};
use bevy_ecs::world::unsafe_world_cell::UnsafeWorldCell;
use bevy_ecs::world::DeferredWorld;
#[cfg(feature = "trace")]
use bevy_log::info_span;
// openlands patch (own, oxide: shared encoders & async finish)
use bevy_platform::time::Instant;
#[cfg(not(target_arch = "wasm32"))]
use bevy_tasks::Task;
use core::marker::PhantomData;
use core::time::Duration;
use std::sync::{Mutex, MutexGuard, PoisonError};
use wgpu::CommandBuffer;

#[derive(Default)]
struct PendingCommandBuffersInner {
    commands: Vec<PendingCommandBuffer>,
    // openlands patch (own, oxide: shared encoders)
    in_order: bool,
    open: Option<(CommandEncoder, Duration, Cow<'static, str>)>,
}

impl PendingCommandBuffersInner {
    // openlands patch (own, oxide: shared encoders)
    fn close(&mut self) {
        if let Some((encoder, _, name)) = self.open.take() {
            self.push_encoder(encoder, name);
        }
    }

    // openlands patch (own, oxide: async finish) + (own, M3 encode timers): start `encoder.finish()`
    // immediately on the private `"Encoding"` pool while preserving M3 per-encoder timings.
    fn push_encoder(&mut self, encoder: CommandEncoder, name: Cow<'static, str>) {
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.commands.push(PendingCommandBuffer::Finishing(
                super::submission::encoding().spawn(async move {
                    #[cfg(feature = "trace")]
                    let _span =
                        info_span!("finish_command_buffer", system = name.as_ref()).entered();
                    let timer = super::encode_timing::start();
                    let buffer = encoder.finish();
                    if let Some((hook, start)) = timer {
                        hook(super::encode_timing::EncodeEvent::Finish {
                            name: &name,
                            elapsed: start.elapsed(),
                        });
                    }
                    buffer
                }),
            ));
        }
        #[cfg(target_arch = "wasm32")]
        self.commands.push(PendingCommandBuffer::Encoder { encoder, name });
    }
}

// openlands patch (own, oxide: shared encoders): time budget for consecutive systems sharing one
// command encoder before closing it for background `finish()`.
const RECORDED_IN_ONE: Duration = Duration::from_micros(60);

enum PendingCommandBuffer {
    Buffer(CommandBuffer),
    // openlands patch (own, oxide: async finish)
    #[cfg(not(target_arch = "wasm32"))]
    Finishing(Task<CommandBuffer>),
    Encoder {
        encoder: CommandEncoder,
        // openlands patch (own, M3 encode timers): the name is kept without `trace` too (encode_timing.rs)
        name: Cow<'static, str>,
    },
}

wgpu_wrapper!(struct WgpuPendingCommandBuffersInner(PendingCommandBuffersInner));

/// A resource that holds command buffers and encoders that are pending submission to the render queue.
///
/// openlands patch (own, oxide: shared encoders): guarded by a `Mutex` so [`RenderContext`] systems
/// running in order can hand off a shared command encoder.
#[derive(Resource)]
pub struct PendingCommandBuffers(Mutex<WgpuPendingCommandBuffersInner>);

impl Default for PendingCommandBuffers {
    fn default() -> Self {
        Self(Mutex::new(WgpuPendingCommandBuffersInner::new(
            PendingCommandBuffersInner::default(),
        )))
    }
}

impl PendingCommandBuffers {
    fn inner(&mut self) -> &mut PendingCommandBuffersInner {
        self.0.get_mut().unwrap_or_else(PoisonError::into_inner)
    }

    fn lock(&self) -> MutexGuard<'_, WgpuPendingCommandBuffersInner> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }

    // openlands patch (own, oxide: shared encoders)
    /// Enables or disables encoder sharing across consecutive [`RenderContext`] systems running in
    /// topological order under a `SingleThreadedExecutor`.
    pub fn set_in_order(&mut self, in_order: bool) {
        let inner = self.inner();
        inner.close();
        inner.in_order = in_order;
    }

    // openlands patch (own, oxide: async submission) + (own, M3 encode timers) + (own, CW-5b)
    /// Submits all pending commands on the dedicated `"Submission"` thread without blocking the
    /// render thread, preserving M3 `encode_timing` and CW-5b `QueueCounts`.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn submit_aside(&mut self, queue: &super::RenderQueue, device: &RenderDevice) {
        let inner = self.inner();
        inner.close();
        if inner.commands.is_empty() {
            return;
        }
        let commands = core::mem::take(&mut inner.commands);
        let queue = queue.at_once().clone();
        let device = device.clone();
        super::submission::submit(move || {
            #[cfg(feature = "trace")]
            let _span = info_span!("submit_aside").entered();
            let mut buffers = finish_parallel(commands.into_iter()).peekable();
            if buffers.peek().is_some() {
                super::encode_timing::poll_if_enabled(&device);
                let timer = super::encode_timing::start();
                let mut n = 0u64;
                queue.submit(buffers.inspect(|_| n += 1));
                super::encode_timing::count(super::encode_timing::QueueOp::Submit, n);
                if let Some((hook, start)) = timer {
                    hook(super::encode_timing::EncodeEvent::Submit(start.elapsed()));
                }
            }
        });
    }

    pub fn push(&mut self, buffers: impl IntoIterator<Item = CommandBuffer>) {
        let inner = self.inner();
        inner.close();
        inner
            .commands
            .extend(buffers.into_iter().map(PendingCommandBuffer::Buffer));
    }

    fn append(&mut self, commands: &mut Vec<PendingCommandBuffer>) {
        let inner = self.inner();
        inner.close();
        for command in commands.drain(..) {
            match command {
                PendingCommandBuffer::Encoder { encoder, name } => {
                    inner.push_encoder(encoder, name);
                }
                other => inner.commands.push(other),
            }
        }
    }

    pub fn push_encoder(&mut self, encoder: CommandEncoder, name: impl Into<Cow<'static, str>>) {
        let inner = self.inner();
        inner.close();
        inner.push_encoder(encoder, name.into());
    }

    pub fn finish(&mut self) -> impl Iterator<Item = CommandBuffer> {
        #[cfg(feature = "trace")]
        let _finish_command_buffers_span = info_span!("finish_command_buffers").entered();

        let inner = self.inner();
        inner.close();
        let commands = inner.commands.drain(..);

        #[cfg(target_arch = "wasm32")]
        {
            finish_sequential(commands)
        }

        #[cfg(not(target_arch = "wasm32"))]
        {
            finish_parallel(commands)
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn len(&self) -> usize {
        let inner = self.lock();
        inner.commands.len() + usize::from(inner.open.is_some())
    }
}

/// Finishes pending command buffers sequentially, preserving their order.
///
/// Used on wasm, where wgpu command encoders and buffers are `!Send` and so
/// cannot be finished across task pool threads.
#[cfg(target_arch = "wasm32")]
fn finish_sequential(
    commands: impl Iterator<Item = PendingCommandBuffer>,
) -> impl Iterator<Item = CommandBuffer> {
    commands.into_iter().map(|command| match command {
        PendingCommandBuffer::Buffer(command_buffer) => command_buffer,
        PendingCommandBuffer::Encoder { encoder, .. } => encoder.finish(),
    })
}

/// Finishes pending command encoders in parallel on the private `"Encoding"` pool,
/// then reassembles the command buffers in their original order.
#[cfg(not(target_arch = "wasm32"))]
fn finish_parallel(
    commands: impl Iterator<Item = PendingCommandBuffer>,
) -> impl Iterator<Item = CommandBuffer> {
    let mut command_buffers = Vec::with_capacity(commands.size_hint().0);
    // openlands patch (own, M3 encode timers)
    let wall = super::encode_timing::start();
    // openlands patch (own, oxide: async finish): private `"Encoding"` pool (never `ComputeTaskPool`)
    let mut finished_encoders = super::submission::encoding().scope(|scope| {
        for (index, command) in commands.into_iter().enumerate() {
            match command {
                PendingCommandBuffer::Buffer(command_buffer) => {
                    command_buffers.push((index, command_buffer));
                }
                PendingCommandBuffer::Finishing(task) => {
                    scope.spawn(async move { (index, task.await) });
                }
                PendingCommandBuffer::Encoder { encoder, name } => {
                    scope.spawn(async move {
                        #[cfg(feature = "trace")]
                        let _span =
                            info_span!("finish_command_buffer", system = name.as_ref()).entered();
                        // openlands patch (own, M3 encode timers)
                        let timer = super::encode_timing::start();
                        let buffer = encoder.finish();
                        if let Some((hook, start)) = timer {
                            hook(super::encode_timing::EncodeEvent::Finish {
                                name: &name,
                                elapsed: start.elapsed(),
                            });
                        }
                        (index, buffer)
                    });
                }
            }
        }
    });
    // openlands patch (own, M3 encode timers)
    if let Some((hook, start)) = wall {
        hook(super::encode_timing::EncodeEvent::FinishWall(start.elapsed()));
    }

    command_buffers.append(&mut finished_encoders);
    command_buffers.sort_unstable_by_key(|(index, _)| *index);
    command_buffers
        .into_iter()
        .map(|(_, command_buffer)| command_buffer)
}

#[derive(Default)]
struct RenderContextStateInner {
    command_encoder: Option<CommandEncoder>,
    commands: Vec<PendingCommandBuffer>,
    render_device: Option<RenderDevice>,
    // openlands patch (own, M3 encode timers): the label of the first tracked render pass this system
    // began, kept only while the encode-timing hook is installed; names the system's encoders when the
    // system name is empty (no `debug` feature).
    first_pass_label: Option<String>,
    // openlands patch (own, oxide: shared encoders): start instant, prior recorded time, and label
    // of a shared encoder borrowed from `PendingCommandBuffers::open`.
    shared: Option<(Instant, Duration, Cow<'static, str>)>,
}

impl RenderContextStateInner {
    fn flush_encoder(&mut self) {
        if let Some(encoder) = self.command_encoder.take() {
            self.commands.push(PendingCommandBuffer::Encoder {
                encoder,
                // openlands patch (own, M3 encode timers): name kept without `trace`
                name: "RenderContextState::flush_encoder".into(),
            });
        }
    }
}

wgpu_wrapper!(struct WgpuRenderContextStateInner(RenderContextStateInner));

/// A resource that holds the current render context state, including command encoder and command buffers.
/// This is used internally by the [`RenderContext`] system parameter. Implements [`SystemBuffer`] to
/// append command buffers and unfinished encoders in topological system order. Pending encoders are
/// finished in parallel immediately before submission.
pub struct RenderContextState(WgpuRenderContextStateInner);

impl Default for RenderContextState {
    fn default() -> Self {
        Self(WgpuRenderContextStateInner::new(
            RenderContextStateInner::default(),
        ))
    }
}

impl RenderContextState {
    fn flush_encoder(&mut self) {
        self.0.flush_encoder();
    }

    fn command_encoder(&mut self, label: &str) -> &mut CommandEncoder {
        let render_device = self
            .0
            .render_device
            .clone()
            .expect("RenderDevice must be set before accessing command_encoder");

        self.0.command_encoder.get_or_insert_with(|| {
            render_device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some(label) })
        })
    }
}

impl SystemBuffer for RenderContextState {
    fn queue(&mut self, _system_meta: &SystemMeta, mut world: DeferredWorld) {
        #[cfg(feature = "trace")]
        let _span =
            info_span!("RenderContextState::apply", system = %_system_meta.name()).entered();

        let inner = &mut *self.0;

        inner.flush_encoder();

        // openlands patch (own, M3 encode timers): names also when the encode-timing hook is installed
        let first_pass_label = inner.first_pass_label.take();
        if cfg!(feature = "trace") || super::encode_timing::hook().is_some() {
            for command in &mut inner.commands {
                if let PendingCommandBuffer::Encoder { name, .. } = command {
                    *name = _system_meta.name().clone().into();
                    // No system name (without the `debug` feature it is the placeholder
                    // `<Enable the debug feature to see the name>`): the first render pass's label, as
                    // `pass:<label>`.
                    if name.is_empty() || name.starts_with('<') {
                        if let Some(label) = &first_pass_label {
                            *name = format!("pass:{label}").into();
                        }
                    }
                }
            }
        }

        if !inner.commands.is_empty() {
            let mut pending = world.resource_mut::<PendingCommandBuffers>();
            pending.append(&mut inner.commands);
        }

        inner.render_device = None;
    }
}

/// A system parameter that provides access to a command encoder and render device for issuing
/// rendering commands inside any system running beneath the root [`super::RenderGraph`] schedule in the
/// [`super::render_system`] system.
#[derive(SystemParam)]
pub struct RenderContext<'w, 's> {
    state: Deferred<'s, RenderContextState>,
    system_name: SystemName,
    render_device: Res<'w, RenderDevice>,
    diagnostics_recorder: Option<Res<'w, DiagnosticsRecorder>>,
    // openlands patch (own, oxide: shared encoders)
    pending: Res<'w, PendingCommandBuffers>,
}

// openlands patch (own, oxide: shared encoders): hand the open encoder back to
// `PendingCommandBuffers` for the next system, or close it for background `finish()` once it has
// accumulated more than `RECORDED_IN_ONE`.
impl Drop for RenderContext<'_, '_> {
    fn drop(&mut self) {
        let inner = &mut *self.state.0;
        let Some((since, before, mut label)) = inner.shared.take() else {
            return;
        };
        let first_pass = inner.first_pass_label.take();
        let mut pending = self.pending.lock();
        for command in inner.commands.drain(..) {
            pending.close();
            match command {
                PendingCommandBuffer::Encoder { encoder, name } => {
                    pending.push_encoder(encoder, name);
                }
                other => pending.commands.push(other),
            }
        }
        let Some(encoder) = inner.command_encoder.take() else {
            return;
        };
        pending.close();
        if label.is_empty() {
            let sys = self.system_name.as_str();
            if let Some(pass) = first_pass {
                label = Cow::Owned(format!("pass:{pass}"));
            } else if !sys.is_empty() && !sys.starts_with('<') {
                label = Cow::Owned(sys.to_owned());
            } else {
                label = Cow::Borrowed("shared_encoder");
            }
        }
        let recorded = before + since.elapsed();
        pending.open = Some((encoder, recorded, label));
        if recorded > RECORDED_IN_ONE {
            pending.close();
        }
    }
}

impl<'w, 's> RenderContext<'w, 's> {
    fn ensure_device(&mut self) {
        if self.state.0.render_device.is_none() {
            self.state.0.render_device = Some(self.render_device.clone());
        }
        // openlands patch (own, oxide: shared encoders)
        if self.state.0.command_encoder.is_none() && self.state.0.shared.is_none() {
            let mut pending = self.pending.lock();
            if pending.in_order {
                let (encoder, before, label) = match pending.open.take() {
                    Some((encoder, before, label)) => (Some(encoder), before, label),
                    None => (None, Duration::ZERO, Cow::Borrowed("")),
                };
                self.state.0.command_encoder = encoder;
                self.state.0.shared = Some((Instant::now(), before, label));
            }
        }
    }

    /// Returns the render device associated with this render context.
    pub fn render_device(&self) -> &RenderDevice {
        &self.render_device
    }

    /// Returns the diagnostics recorder, if available.
    pub fn diagnostic_recorder(&self) -> Option<Res<'w, DiagnosticsRecorder>> {
        self.diagnostics_recorder.as_ref().map(Res::clone)
    }

    /// Returns the current command encoder, creating one if it does not already exist.
    pub fn command_encoder(&mut self) -> &mut CommandEncoder {
        self.ensure_device();
        self.state.command_encoder(self.system_name.as_str())
    }

    /// Begins a tracked render pass with the given descriptor.
    pub fn begin_tracked_render_pass<'a>(
        &'a mut self,
        descriptor: RenderPassDescriptor<'_>,
    ) -> TrackedRenderPass<'a> {
        self.ensure_device();

        // openlands patch (own, M3 encode timers)
        if self.state.0.first_pass_label.is_none() && super::encode_timing::hook().is_some() {
            self.state.0.first_pass_label = descriptor.label.map(str::to_owned);
        }

        let command_encoder = self.state.0.command_encoder.get_or_insert_with(|| {
            self.render_device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some(self.system_name.as_str()),
                })
        });

        let render_pass = command_encoder.begin_render_pass(&descriptor);
        TrackedRenderPass::new(&self.render_device, render_pass)
    }

    /// Adds a finished command buffer to be submitted later.
    pub fn add_command_buffer(&mut self, command_buffer: CommandBuffer) {
        self.ensure_device(); // openlands patch (own, oxide: shared encoders)
        self.state.flush_encoder();
        self.state
            .0
            .commands
            .push(PendingCommandBuffer::Buffer(command_buffer));
    }
}

/// A system parameter that can be used to explicitly flush pending command buffers to the render queue.
/// This is typically not necessary, as command buffers are automatically flushed at the end of each
/// render system. However, in some cases it may be useful to flush command buffers earlier.
#[derive(SystemParam)]
pub struct FlushCommands<'w> {
    pending: ResMut<'w, PendingCommandBuffers>,
    queue: Res<'w, super::RenderQueue>,
}

impl<'w> FlushCommands<'w> {
    /// Flushes all pending command buffers to the render queue.
    pub fn flush(&mut self) {
        let mut buffers = self.pending.finish().peekable();
        if buffers.peek().is_some() {
            // openlands patch (own, M3 encode timers)
            let timer = super::encode_timing::start();
            self.queue.submit(buffers);
            if let Some((hook, start)) = timer {
                hook(super::encode_timing::EncodeEvent::Submit(start.elapsed()));
            }
        }
    }
}

/// The entity corresponding to the current view being rendered.
#[derive(Resource, Debug, Clone, Copy, PartialEq, Eq, Deref, DerefMut)]
pub struct CurrentView(pub Entity);

/// A query that fetches components for the entity corresponding to the current view being rendered,
/// as defined by the [`CurrentView`] resource, equivalent to `query.get(current_view.entity())`.
pub struct ViewQuery<'w, 's, D: QueryData, F: QueryFilter = ()> {
    entity: Entity,
    item: D::Item<'w, 's>,
    _filter: PhantomData<F>,
}

impl<'w, 's, D: QueryData, F: QueryFilter> ViewQuery<'w, 's, D, F> {
    #[inline]
    pub fn entity(&self) -> Entity {
        self.entity
    }

    #[inline]
    pub fn into_inner(self) -> D::Item<'w, 's> {
        self.item
    }
}

pub struct ViewQueryState<D: QueryData, F: QueryFilter> {
    resource_id: ComponentId,
    query_state: QueryState<D, F>,
}

// SAFETY: ViewQuery accesses the CurrentView resource (read) and query components.
// Access is properly registered in init_access.
unsafe impl<'a, D: QueryData + 'static, F: QueryFilter + 'static> SystemParam
    for ViewQuery<'a, '_, D, F>
{
    type State = ViewQueryState<D, F>;
    type Item<'w, 's> = ViewQuery<'w, 's, D, F>;

    fn init_state(world: &mut World) -> Self::State {
        ViewQueryState {
            resource_id: world
                .components_registrator()
                .register_component::<CurrentView>(),
            query_state: QueryState::new(world),
        }
    }

    fn init_access(
        state: &Self::State,
        system_meta: &mut SystemMeta,
        system_access: &mut SystemAccess,
        world: &mut World,
    ) {
        let component_access_set = system_access.require_shared_access::<Self>(system_meta);
        component_access_set.add_resource_read(state.resource_id);

        <Query<'_, '_, D, F> as SystemParam>::init_access(
            &state.query_state,
            system_meta,
            system_access,
            world,
        );
    }

    #[inline]
    unsafe fn get_param<'w, 's>(
        state: &'s mut Self::State,
        _system_meta: &SystemMeta,
        world: UnsafeWorldCell<'w>,
        _change_tick: Tick,
    ) -> Result<Self::Item<'w, 's>, SystemParamValidationError> {
        // SAFETY: We have registered resource read access in init_access
        let current_view = unsafe { world.get_resource::<CurrentView>() };

        let Some(current_view) = current_view else {
            return Err(SystemParamValidationError::skipped::<Self>(
                "CurrentView resource not present",
            ));
        };

        let entity = current_view.entity();

        // SAFETY: Query state access is properly registered in init_access.
        // The caller ensures the world matches the one used in init_state.
        let item = unsafe { state.query_state.get_unchecked(world, entity) }.map_err(|_| {
            SystemParamValidationError::skipped::<Self>("Current view entity does not match query")
        })?;

        Ok(ViewQuery {
            entity,
            item,
            _filter: PhantomData,
        })
    }
}

// SAFETY: ViewQuery with ReadOnlyQueryData only reads from the world.
unsafe impl<'w, 's, D: bevy_ecs::query::ReadOnlyQueryData + 'static, F: QueryFilter + 'static>
    bevy_ecs::system::ReadOnlySystemParam for ViewQuery<'w, 's, D, F>
{
}
