#!/usr/bin/env python3
"""
Job Application Automation System

Uses macOS Cocoa layer (via PyObjC) for human-like mouse/keyboard control.
Designed for interactive, supervised mass-applying to developer positions.
"""

import subprocess
import time
import random
import math
import json
import os
from dataclasses import dataclass, field
from typing import Optional, Tuple, List, Callable
from enum import Enum, auto


# =============================================================================
# CONFIGURATION
# =============================================================================

@dataclass
class Config:
    """User-configurable settings."""
    # Your profile data (pre-fill for common questions)
    name: str = "$FULLNAME"
    email: str = "$EMAIL"
    phone: str = "+$PHONE"
    city_state: str = "$CITY, $STATE"
    zip_code: str = "$ZIP"

    # Timing (in seconds) - these add human-like variance
    min_pause: float = 0.3
    max_pause: float = 1.5
    typing_speed_cpm: int = 350  # characters per minute
    mouse_speed: float = 0.4  # seconds for mouse movement

    # Behavior
    enable_mouse_drift: bool = True  # occasional mouse wander
    enable_scroll_variance: bool = True
    leave_page_probability: float = 0.05  # occasionally "alt-tab away"

    # Safety
    dry_run: bool = False  # if True, don't actually click/type
    confirm_before_submit: bool = True  # always ask before final submit


# =============================================================================
# MACOS COCOA MOUSE/KEYBOARD CONTROL
# =============================================================================

class CocoaController:
    """
    Native macOS mouse and keyboard control using Quartz/CoreGraphics.
    Falls back to AppleScript for some operations.
    """

    def __init__(self, config: Config):
        self.config = config
        self._check_accessibility()

    def _check_accessibility(self):
        """Check if we have accessibility permissions."""
        # This will be checked when we first try to use CGEvent
        pass

    def get_mouse_position(self) -> Tuple[int, int]:
        """Get current mouse position."""
        script = 'tell application "System Events" to return (get position of mouse)'
        # Actually use Quartz for this
        from Quartz import CGEventCreate, CGEventGetLocation
        event = CGEventCreate(None)
        point = CGEventGetLocation(event)
        return (int(point.x), int(point.y))

    def move_mouse(self, x: int, y: int, human_like: bool = True):
        """Move mouse to position, optionally with human-like curve."""
        if self.config.dry_run:
            print(f"[DRY RUN] Would move mouse to ({x}, {y})")
            return

        from Quartz import (
            CGEventCreateMouseEvent, CGEventPost, kCGEventMouseMoved,
            kCGHIDEventTap, CGPointMake
        )

        if human_like:
            self._human_mouse_move(x, y)
        else:
            event = CGEventCreateMouseEvent(
                None, kCGEventMouseMoved, CGPointMake(x, y), 0
            )
            CGEventPost(kCGHIDEventTap, event)

    def _human_mouse_move(self, target_x: int, target_y: int):
        """Move mouse with bezier curve and variable speed like a human."""
        from Quartz import (
            CGEventCreateMouseEvent, CGEventPost, kCGEventMouseMoved,
            kCGHIDEventTap, CGPointMake
        )

        start_x, start_y = self.get_mouse_position()

        # Generate bezier control points for natural curve
        dist = math.sqrt((target_x - start_x)**2 + (target_y - start_y)**2)

        # More points for longer distances
        steps = max(20, int(dist / 10))

        # Random control points for bezier curve (adds natural arc)
        ctrl1_x = start_x + (target_x - start_x) * 0.3 + random.randint(-50, 50)
        ctrl1_y = start_y + (target_y - start_y) * 0.3 + random.randint(-50, 50)
        ctrl2_x = start_x + (target_x - start_x) * 0.7 + random.randint(-30, 30)
        ctrl2_y = start_y + (target_y - start_y) * 0.7 + random.randint(-30, 30)

        # Generate points along bezier curve
        for i in range(steps + 1):
            t = i / steps

            # Cubic bezier formula
            x = (1-t)**3 * start_x + 3*(1-t)**2*t * ctrl1_x + 3*(1-t)*t**2 * ctrl2_x + t**3 * target_x
            y = (1-t)**3 * start_y + 3*(1-t)**2*t * ctrl1_y + 3*(1-t)*t**2 * ctrl2_y + t**3 * target_y

            event = CGEventCreateMouseEvent(
                None, kCGEventMouseMoved, CGPointMake(int(x), int(y)), 0
            )
            CGEventPost(kCGHIDEventTap, event)

            # Variable speed - slower at start and end (ease in/out)
            speed_factor = 4 * t * (1 - t)  # parabola peaking at 0.5
            delay = (self.config.mouse_speed / steps) * (0.5 + speed_factor)
            time.sleep(delay)

    def click(self, x: Optional[int] = None, y: Optional[int] = None,
              button: str = 'left', clicks: int = 1):
        """Click at position (or current position if not specified)."""
        if x is not None and y is not None:
            self.move_mouse(x, y)
            self._random_pause(0.05, 0.15)  # small pause before click

        if self.config.dry_run:
            pos = (x, y) if x else self.get_mouse_position()
            print(f"[DRY RUN] Would {button}-click at {pos}")
            return

        from Quartz import (
            CGEventCreateMouseEvent, CGEventPost, CGEventSetIntegerValueField,
            kCGEventLeftMouseDown, kCGEventLeftMouseUp,
            kCGEventRightMouseDown, kCGEventRightMouseUp,
            kCGHIDEventTap, CGPointMake, kCGMouseEventClickState
        )

        curr_x, curr_y = self.get_mouse_position()
        point = CGPointMake(curr_x, curr_y)

        if button == 'left':
            down_type, up_type = kCGEventLeftMouseDown, kCGEventLeftMouseUp
            btn = 0
        else:
            down_type, up_type = kCGEventRightMouseDown, kCGEventRightMouseUp
            btn = 1

        for click_num in range(clicks):
            down = CGEventCreateMouseEvent(None, down_type, point, btn)
            up = CGEventCreateMouseEvent(None, up_type, point, btn)

            if clicks > 1:
                CGEventSetIntegerValueField(down, kCGMouseEventClickState, click_num + 1)
                CGEventSetIntegerValueField(up, kCGMouseEventClickState, click_num + 1)

            CGEventPost(kCGHIDEventTap, down)
            time.sleep(random.uniform(0.02, 0.08))  # human-like hold
            CGEventPost(kCGHIDEventTap, up)

            if click_num < clicks - 1:
                time.sleep(random.uniform(0.05, 0.12))

    def type_text(self, text: str, human_like: bool = True):
        """Type text with human-like timing variance."""
        if self.config.dry_run:
            print(f"[DRY RUN] Would type: {text[:50]}...")
            return

        from Quartz import (
            CGEventCreateKeyboardEvent, CGEventPost, CGEventKeyboardSetUnicodeString,
            kCGHIDEventTap
        )

        for char in text:
            # Create keyboard event
            event_down = CGEventCreateKeyboardEvent(None, 0, True)
            event_up = CGEventCreateKeyboardEvent(None, 0, False)

            # Set the unicode character
            CGEventKeyboardSetUnicodeString(event_down, 1, char)
            CGEventKeyboardSetUnicodeString(event_up, 1, char)

            CGEventPost(kCGHIDEventTap, event_down)
            CGEventPost(kCGHIDEventTap, event_up)

            if human_like:
                # Variable typing speed
                base_delay = 60 / self.config.typing_speed_cpm
                variance = random.uniform(0.7, 1.5)

                # Occasional longer pauses (thinking)
                if random.random() < 0.02:
                    variance *= random.uniform(2, 4)

                time.sleep(base_delay * variance)

    def press_key(self, key: str, modifiers: List[str] = None):
        """Press a special key (enter, tab, escape, etc.) with optional modifiers."""
        if self.config.dry_run:
            mod_str = '+'.join(modifiers) + '+' if modifiers else ''
            print(f"[DRY RUN] Would press: {mod_str}{key}")
            return

        # Use AppleScript for reliability with special keys
        key_map = {
            'enter': 'return', 'return': 'return',
            'tab': 'tab', 'escape': 'escape', 'esc': 'escape',
            'space': 'space', 'delete': 'delete', 'backspace': 'delete',
            'up': 'up arrow', 'down': 'down arrow',
            'left': 'left arrow', 'right': 'right arrow',
        }

        key_name = key_map.get(key.lower(), key)

        modifier_map = {
            'cmd': 'command down', 'command': 'command down',
            'ctrl': 'control down', 'control': 'control down',
            'alt': 'option down', 'option': 'option down',
            'shift': 'shift down',
        }

        mod_str = ''
        if modifiers:
            mod_parts = [modifier_map.get(m.lower(), '') for m in modifiers]
            mod_str = ' using {' + ', '.join(mod_parts) + '}'

        script = f'tell application "System Events" to key code {self._key_code(key_name)}{mod_str}'

        # Simpler approach using keystroke
        if key_name in ['return', 'tab', 'escape', 'space', 'delete']:
            if modifiers:
                mod_str = ' using {' + ', '.join([modifier_map[m.lower()] for m in modifiers]) + '}'
            script = f'tell application "System Events" to keystroke {key_name}{mod_str}'

        subprocess.run(['osascript', '-e', script], capture_output=True)

    def _key_code(self, key: str) -> int:
        """Get key code for special keys."""
        codes = {
            'return': 36, 'tab': 48, 'space': 49, 'delete': 51,
            'escape': 53, 'up arrow': 126, 'down arrow': 125,
            'left arrow': 123, 'right arrow': 124,
        }
        return codes.get(key, 0)

    def scroll(self, amount: int, horizontal: bool = False):
        """Scroll by amount (positive = down/right, negative = up/left)."""
        if self.config.dry_run:
            direction = 'horizontal' if horizontal else 'vertical'
            print(f"[DRY RUN] Would scroll {direction} by {amount}")
            return

        from Quartz import CGEventCreateScrollWheelEvent, CGEventPost, kCGHIDEventTap, kCGScrollEventUnitLine

        # Add variance for human-like scrolling
        if self.config.enable_scroll_variance:
            # Break into smaller chunks with pauses
            chunk_size = random.randint(1, 3)
            remaining = abs(amount)
            direction = 1 if amount > 0 else -1

            while remaining > 0:
                scroll_amt = min(chunk_size, remaining) * direction

                if horizontal:
                    event = CGEventCreateScrollWheelEvent(None, kCGScrollEventUnitLine, 2, 0, scroll_amt)
                else:
                    event = CGEventCreateScrollWheelEvent(None, kCGScrollEventUnitLine, 1, scroll_amt)

                CGEventPost(kCGHIDEventTap, event)
                remaining -= chunk_size

                if remaining > 0:
                    time.sleep(random.uniform(0.02, 0.08))
        else:
            if horizontal:
                event = CGEventCreateScrollWheelEvent(None, kCGScrollEventUnitLine, 2, 0, amount)
            else:
                event = CGEventCreateScrollWheelEvent(None, kCGScrollEventUnitLine, 1, amount)
            CGEventPost(kCGHIDEventTap, event)

    def _random_pause(self, min_s: float = None, max_s: float = None):
        """Random pause for human-like behavior."""
        min_s = min_s or self.config.min_pause
        max_s = max_s or self.config.max_pause
        time.sleep(random.uniform(min_s, max_s))


# =============================================================================
# SCREEN CAPTURE AND ELEMENT DETECTION
# =============================================================================

class ScreenReader:
    """Capture screen and find UI elements."""

    def __init__(self):
        self._last_capture = None
        self._last_capture_time = 0

    def capture_screen(self, region: Tuple[int, int, int, int] = None) -> bytes:
        """Capture screen (or region) and return PNG data."""
        import Quartz
        from Quartz import CGWindowListCreateImage, kCGWindowListOptionOnScreenOnly, kCGNullWindowID

        if region:
            x, y, w, h = region
            rect = Quartz.CGRectMake(x, y, w, h)
        else:
            rect = Quartz.CGRectInfinite

        image = CGWindowListCreateImage(
            rect, kCGWindowListOptionOnScreenOnly, kCGNullWindowID, 0
        )

        # Convert to PNG data
        from Quartz import CGImageDestinationCreateWithData, CGImageDestinationAddImage, CGImageDestinationFinalize
        from CoreFoundation import CFDataCreateMutable
        import UniformTypeIdentifiers

        data = CFDataCreateMutable(None, 0)
        dest = CGImageDestinationCreateWithData(data, 'public.png', 1, None)
        CGImageDestinationAddImage(dest, image, None)
        CGImageDestinationFinalize(dest)

        self._last_capture = bytes(data)
        self._last_capture_time = time.time()

        return self._last_capture

    def save_screenshot(self, path: str, region: Tuple[int, int, int, int] = None):
        """Save screenshot to file."""
        data = self.capture_screen(region)
        with open(path, 'wb') as f:
            f.write(data)

    def get_firefox_window_bounds(self) -> Optional[Tuple[int, int, int, int]]:
        """Get the bounds of the Firefox window."""
        script = '''
        tell application "System Events"
            tell process "Firefox"
                set win to front window
                set winPos to position of win
                set winSize to size of win
                return {item 1 of winPos, item 2 of winPos, item 1 of winSize, item 2 of winSize}
            end tell
        end tell
        '''
        result = subprocess.run(['osascript', '-e', script], capture_output=True, text=True)
        if result.returncode == 0:
            parts = result.stdout.strip().split(', ')
            return tuple(int(p) for p in parts)
        return None

    def focus_firefox(self):
        """Bring Firefox to foreground."""
        script = 'tell application "Firefox" to activate'
        subprocess.run(['osascript', '-e', script])
        time.sleep(0.3)


# =============================================================================
# INDEED APPLICATION STATE MACHINE
# =============================================================================

class PageState(Enum):
    """Detected page states in Indeed application flow."""
    UNKNOWN = auto()
    JOB_LISTING = auto()           # Main job listing page with "Apply now"
    JOB_LISTING_EXTERNAL = auto()  # Job with "Apply on company site"
    LOCATION_REVIEW = auto()        # Location/address form
    RESUME_SELECT = auto()          # Choose resume type
    RESUME_REVIEW = auto()          # Review/edit resume
    QUESTIONS = auto()              # Screening questions
    REVIEW_APPLICATION = auto()     # Final review before submit
    SUBMITTED = auto()              # Application submitted
    EXPIRED = auto()                # Job expired
    EXTERNAL_SITE = auto()          # Redirected to company site
    LOADING = auto()                # Loading/processing screen
    ERROR = auto()                  # Error state


@dataclass
class DetectedElement:
    """A UI element detected on screen."""
    type: str  # 'button', 'input', 'text', 'link'
    text: str
    bounds: Tuple[int, int, int, int]  # x, y, width, height
    confidence: float = 1.0

    @property
    def center(self) -> Tuple[int, int]:
        x, y, w, h = self.bounds
        return (x + w // 2, y + h // 2)


class IndeedNavigator:
    """
    Navigate Indeed's job application flow.
    Uses visual detection and known URL patterns.
    """

    def __init__(self, controller: CocoaController, screen: ScreenReader, config: Config):
        self.controller = controller
        self.screen = screen
        self.config = config
        self.current_state = PageState.UNKNOWN
        self.application_data = {}

    def detect_page_state(self) -> PageState:
        """Detect current page state from URL and visual elements."""
        url = self._get_firefox_url()

        if not url:
            return PageState.UNKNOWN

        # URL-based detection
        if 'smartapply.indeed.com' in url:
            if '/form/profile-location' in url:
                return PageState.LOCATION_REVIEW
            elif '/form/resume-selection' in url:
                return PageState.RESUME_SELECT
            elif '/applybyapplyablejobid' in url:
                return PageState.LOADING
            else:
                return PageState.QUESTIONS

        elif 'profile.indeed.com/tailored-resume' in url:
            return PageState.RESUME_REVIEW

        elif 'indeed.com/viewjob' in url:
            # Need to check if expired or has Apply button
            return PageState.JOB_LISTING

        elif any(domain in url for domain in ['jobs.twilio.com', 'myworkdayjobs.com', 'greenhouse.io', 'lever.co']):
            return PageState.EXTERNAL_SITE

        return PageState.UNKNOWN

    def _get_firefox_url(self) -> Optional[str]:
        """Get current Firefox URL via AppleScript."""
        script = '''
        tell application "Firefox"
            set currentURL to URL of active tab of front window
            return currentURL
        end tell
        '''
        # Firefox doesn't support this directly, need accessibility or copy from address bar
        # Alternative: use cmd+L, cmd+C
        return self._get_url_via_clipboard()

    def _get_url_via_clipboard(self) -> Optional[str]:
        """Get URL by copying from address bar."""
        import subprocess

        # Save current clipboard
        old_clipboard = subprocess.run(['pbpaste'], capture_output=True, text=True).stdout

        # Focus address bar and copy
        self.controller.press_key('l', ['cmd'])
        time.sleep(0.1)
        self.controller.press_key('c', ['cmd'])
        time.sleep(0.1)
        self.controller.press_key('escape')

        # Get new clipboard
        url = subprocess.run(['pbpaste'], capture_output=True, text=True).stdout.strip()

        # Restore old clipboard (optional, might interfere)
        # subprocess.run(['pbcopy'], input=old_clipboard.encode())

        return url if url.startswith('http') else None

    def click_apply_button(self) -> bool:
        """Find and click the Apply Now button."""
        # The "Apply now" button is typically blue, prominent
        # We'll use keyboard shortcut to find it or known coordinates

        # Strategy: Tab through the page to find the button, or use
        # screen coordinates based on typical Indeed layout

        print("Looking for Apply button...")

        # For now, use a simple approach: the Apply button is usually
        # in a predictable location. In a full implementation, we'd use
        # template matching or OCR.

        # Scroll to top first
        self.controller.press_key('home', ['cmd'])
        time.sleep(0.5)

        # The Apply button on Indeed is typically around (273, 485) relative to content
        # But we need the Firefox window position
        bounds = self.screen.get_firefox_window_bounds()
        if bounds:
            win_x, win_y, win_w, win_h = bounds
            # Approximate button location (this would need calibration)
            btn_x = win_x + 280
            btn_y = win_y + 500

            self.controller.click(btn_x, btn_y)
            return True

        return False

    def fill_location_form(self):
        """Fill out the location review form."""
        print("Filling location form...")

        # The form typically has pre-filled values from profile
        # We just need to click Continue

        # Tab to Continue button and press Enter
        # Or find and click the button

        self._random_human_behavior()

        # Scroll down to see Continue button
        self.controller.scroll(3)
        time.sleep(0.5)

        # Look for Continue button (blue, at bottom of form)
        # For now, just tab to it
        for _ in range(5):
            self.controller.press_key('tab')
            time.sleep(0.1)

        self.controller.press_key('enter')

    def select_resume(self, option: str = 'indeed'):
        """Select resume option: 'ai', 'indeed', or 'upload'."""
        print(f"Selecting resume option: {option}")

        self._random_human_behavior()

        # The resume options are radio buttons
        # AI-tailored is usually pre-selected
        # Tab through to find the right one

        if option == 'indeed':
            # Usually second option
            self.controller.press_key('tab')
            time.sleep(0.2)
            self.controller.press_key('tab')
            time.sleep(0.2)
            self.controller.press_key('space')  # Select radio

        time.sleep(0.3)

        # Click Review/Continue button
        self.controller.scroll(3)
        time.sleep(0.3)
        self.controller.press_key('tab')
        self.controller.press_key('enter')

    def answer_question(self, question_type: str, answer: str = None) -> bool:
        """
        Answer a screening question.
        Returns True if answered, False if needs human input.
        """
        # Common question patterns:
        # - Yes/No skill questions ("Do you have experience in X?")
        # - Dropdown selections
        # - Text input
        # - Radio button choices

        # For now, return False to ask for human input on unknowns
        return False

    def submit_application(self) -> bool:
        """Submit the final application."""
        if self.config.confirm_before_submit:
            return False  # Signal that we need confirmation

        # Find and click Submit button
        self.controller.scroll(5)
        time.sleep(0.3)

        # Tab to submit
        for _ in range(3):
            self.controller.press_key('tab')
            time.sleep(0.1)

        self.controller.press_key('enter')
        return True

    def _random_human_behavior(self):
        """Add random human-like behaviors."""
        r = random.random()

        if r < 0.1 and self.config.enable_mouse_drift:
            # Random mouse drift to whitespace
            bounds = self.screen.get_firefox_window_bounds()
            if bounds:
                x = bounds[0] + random.randint(50, bounds[2] - 50)
                y = bounds[1] + random.randint(50, bounds[3] - 50)
                self.controller.move_mouse(x, y)
                time.sleep(random.uniform(0.2, 0.8))

        elif r < 0.15:
            # Random small scroll
            self.controller.scroll(random.randint(-2, 2))

        elif r < 0.17 and self.config.leave_page_probability > random.random():
            # Briefly "leave" the page (alt-tab away and back)
            self.controller.press_key('tab', ['cmd'])
            time.sleep(random.uniform(1, 3))
            self.controller.press_key('tab', ['cmd'])
            time.sleep(0.5)

        # Always add a small random pause
        self.controller._random_pause()


# =============================================================================
# INTERACTIVE CLI
# =============================================================================

class IndeedApplyCLI:
    """Interactive command-line interface for supervised job applications."""

    def __init__(self):
        self.config = Config()
        self.controller = CocoaController(self.config)
        self.screen = ScreenReader()
        self.navigator = IndeedNavigator(self.controller, self.screen, self.config)

        self.jobs_applied = 0
        self.jobs_skipped = 0
        self.session_start = time.time()

    def run(self):
        """Main interactive loop."""
        print("\n" + "="*60)
        print("  Indeed Job Application Assistant")
        print("="*60)
        print("\nCommands:")
        print("  [a]pply    - Start/continue application on current job")
        print("  [n]ext     - Skip to next job")
        print("  [s]tatus   - Show current page state")
        print("  [c]apture  - Save screenshot")
        print("  [f]ocus    - Focus Firefox window")
        print("  [d]ry-run  - Toggle dry-run mode")
        print("  [q]uit     - Exit")
        print("  [h]elp     - Show this help")
        print("-"*60)

        self.screen.focus_firefox()

        while True:
            try:
                state = self.navigator.detect_page_state()
                state_str = state.name.replace('_', ' ').title()

                cmd = input(f"\n[{state_str}] > ").strip().lower()

                if cmd in ('q', 'quit', 'exit'):
                    self._show_summary()
                    break

                elif cmd in ('h', 'help', '?'):
                    self._show_help()

                elif cmd in ('a', 'apply'):
                    self._do_apply(state)

                elif cmd in ('n', 'next', 'skip'):
                    self._skip_job()

                elif cmd in ('s', 'status'):
                    self._show_status(state)

                elif cmd in ('c', 'capture', 'screenshot'):
                    self._capture_screenshot()

                elif cmd in ('f', 'focus'):
                    self.screen.focus_firefox()

                elif cmd in ('d', 'dry', 'dry-run'):
                    self.config.dry_run = not self.config.dry_run
                    print(f"Dry-run mode: {'ON' if self.config.dry_run else 'OFF'}")

                elif cmd == '':
                    continue

                else:
                    print(f"Unknown command: {cmd}")

            except KeyboardInterrupt:
                print("\n\nInterrupted.")
                self._show_summary()
                break
            except Exception as e:
                print(f"Error: {e}")
                import traceback
                traceback.print_exc()

    def _do_apply(self, state: PageState):
        """Handle apply command based on current state."""

        if state == PageState.JOB_LISTING:
            print("Clicking Apply button...")
            if self.navigator.click_apply_button():
                time.sleep(2)  # Wait for page load
            else:
                print("Could not find Apply button. Please click manually.")

        elif state == PageState.JOB_LISTING_EXTERNAL:
            print("This job requires applying on company site.")
            if input("Open external site? [y/N] ").lower() == 'y':
                self.navigator.click_apply_button()

        elif state == PageState.LOCATION_REVIEW:
            self.navigator.fill_location_form()
            time.sleep(1.5)

        elif state == PageState.RESUME_SELECT:
            print("Resume options: [1] AI-tailored  [2] Indeed Resume  [3] Upload")
            choice = input("Select [1-3, default=2]: ").strip() or '2'
            options = {'1': 'ai', '2': 'indeed', '3': 'upload'}
            self.navigator.select_resume(options.get(choice, 'indeed'))
            time.sleep(1.5)

        elif state == PageState.QUESTIONS:
            print("Screening questions detected.")
            print("Please answer manually, then press Enter to continue.")
            input()

        elif state == PageState.REVIEW_APPLICATION:
            print("\n*** READY TO SUBMIT ***")
            if input("Submit application? [y/N] ").lower() == 'y':
                self.navigator.submit_application()
                self.jobs_applied += 1
                print(f"Application #{self.jobs_applied} submitted!")

        elif state == PageState.SUBMITTED:
            print("Application already submitted!")
            self.jobs_applied += 1

        elif state == PageState.EXPIRED:
            print("This job has expired.")
            self.jobs_skipped += 1

        elif state == PageState.LOADING:
            print("Page is loading, please wait...")
            time.sleep(2)

        elif state == PageState.EXTERNAL_SITE:
            print("You're on an external company site.")
            print("Please complete the application manually.")

        else:
            print(f"Unknown state: {state}")
            print("Please navigate manually or try 'status' command.")

    def _skip_job(self):
        """Skip current job and go to next."""
        self.jobs_skipped += 1
        print(f"Skipped. (Total skipped: {self.jobs_skipped})")
        # Could implement "go back to search results" logic here

    def _show_status(self, state: PageState):
        """Show detailed current status."""
        print(f"\nPage State: {state.name}")
        print(f"Jobs Applied: {self.jobs_applied}")
        print(f"Jobs Skipped: {self.jobs_skipped}")
        print(f"Session Time: {int(time.time() - self.session_start)}s")
        print(f"Dry-run: {'ON' if self.config.dry_run else 'OFF'}")

        url = self.navigator._get_url_via_clipboard()
        if url:
            print(f"Current URL: {url[:70]}...")

    def _capture_screenshot(self):
        """Save a screenshot for debugging."""
        timestamp = time.strftime("%Y%m%d-%H%M%S")
        path = f"screenshot-{timestamp}.png"
        self.screen.save_screenshot(path)
        print(f"Saved: {path}")

    def _show_help(self):
        """Show detailed help."""
        print("""
Indeed Application Assistant - Help
====================================

This tool helps you apply to jobs on Indeed in a semi-automated way.
It controls your mouse and keyboard to navigate the application flow,
but asks for your input at key decision points.

WORKFLOW:
1. Open Firefox with Indeed job search results
2. Click on a job you want to apply to
3. Run this tool and use 'a' to start applying
4. The tool will handle routine steps (location, resume selection)
5. For questions or final submit, it will ask for your input

TIPS:
- Use 'dry-run' mode first to see what would happen
- The tool detects page state from URLs
- For complex application forms, complete manually
- Use 'capture' to save screenshots for debugging

SAFETY:
- Always review before submitting (confirm_before_submit=True)
- The tool adds random delays to appear human-like
- It occasionally moves the mouse randomly or scrolls
""")

    def _show_summary(self):
        """Show session summary."""
        duration = int(time.time() - self.session_start)
        print(f"\n{'='*40}")
        print("Session Summary")
        print(f"{'='*40}")
        print(f"Duration: {duration // 60}m {duration % 60}s")
        print(f"Applications Submitted: {self.jobs_applied}")
        print(f"Jobs Skipped: {self.jobs_skipped}")
        print(f"{'='*40}\n")


# =============================================================================
# ENTRY POINT
# =============================================================================

if __name__ == '__main__':
    import sys

    # Check for required modules
    try:
        import Quartz
    except ImportError:
        print("Error: PyObjC not installed.")
        print("Install with: pip install pyobjc-framework-Quartz pyobjc-framework-CoreFoundation")
        sys.exit(1)

    # Run CLI
    cli = IndeedApplyCLI()
    cli.run()
