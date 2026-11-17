"""Coordination for parallel krn implementers: isolated tree snapshots, then briefs, submissions and acceptance."""

import logging

import cyclopts

from . import accept, audit, brief, coordinator, provenance, review, snapshot, submit

LOG = logging.getLogger(__name__)
APP = cyclopts.App(name="krn-round", help=__doc__.splitlines()[0])
APP.command(snapshot.take_snapshot, name="snapshot")
APP.command(snapshot.show_patch, name="patch")
APP.command(snapshot.apply_patch, name="apply")
APP.command(audit.audit_roadmap, name="audit")
APP.command(coordinator.ready_tasks, name="ready")
APP.command(coordinator.assign_task, name="assign")
APP.command(coordinator.show_status, name="status")
APP.command(coordinator.release_attempt, name="release")
APP.command(brief.write_brief, name="brief")
APP.command(brief.reuse_lookup, name="reuse")
APP.command(submit.submit_job, name="submit")
APP.command(submit.reconcile_jobs, name="reconcile")
APP.command(submit.resolve_attempt, name="resolve")
APP.command(submit.block_attempt, name="block")
APP.command(review.review_feature, name="review")
APP.command(review.accept_review, name="accept-review")
APP.command(provenance.show_verdict, name="provenance")
APP.command(accept.accept_attempt, name="accept")
APP.command(accept.retain_attempt, name="retain")
