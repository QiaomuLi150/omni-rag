# Intake queue policy

*Fixture document (distractor for the M4.1 acceptance test).*

The intake queue holds at most 2,000 waiting requests. When it is full, a new request waits 5 seconds and is then rejected with a busy notice.
