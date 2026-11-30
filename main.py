"""HeadTrack Studio entrypoint."""

from core.profiles import ProfileManager
from core.tracker import HeadTracker
from ui.dashboard import HeadTrackDashboard


def main() -> None:
    profile_manager = ProfileManager("profiles")
    initial_profile = profile_manager.load("Default")
    tracker = HeadTracker(profile=initial_profile, camera_index=0)
    dashboard = HeadTrackDashboard(
        profile_manager=profile_manager,
        tracker=tracker,
        initial_profile=initial_profile,
    )
    dashboard.run()


if __name__ == "__main__":
    main()
